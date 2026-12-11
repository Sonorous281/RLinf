# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Optional

import torch
import torch.distributed
from megatron.core import parallel_state
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.training.training import unwrap_model
from omegaconf import DictConfig

import rlinf.algorithms  # noqa: F401
from rlinf.algorithms.loss_scales import restore_source_dp_normalization
from rlinf.algorithms.registry import (
    calculate_adv_and_returns,
    get_loss_scales,
    policy_loss,
)
from rlinf.algorithms.utils import (
    build_dynamic_advantage_kwargs,
    build_policy_loss_kwargs,
    kl_penalty,
)
from rlinf.data.schema.actor_batch import (
    DynamicActorBatch,
)
from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    RolloutResult,
)
from rlinf.hybrid_engines.megatron.utils import (
    align_next_token_scores,
    postprocess_ragged_seqs,
    preprocess_ragged_seqs,
)
from rlinf.scheduler import Channel
from rlinf.utils.data_iter_utils import (
    get_iterator_k_split,
)
from rlinf.utils.distributed import (
    DynamicDPBalancePlan,
    balance_dynamic_actor_batch,
    compute_rollout_metrics_dynamic,
    masked_normalization,
    unbalance_dynamic_row_tensors,
    vocab_parallel_entropy_and_log_probs,
    vocab_parallel_log_probs_from_logits,
)
from rlinf.utils.metric_utils import (
    compute_dp_staleness_metrics,
)
from rlinf.utils.placement import (
    ModelParallelComponentPlacement,
    PlacementMode,
)
from rlinf.utils.utils import (
    MicrobatchLossContext,
    clear_memory,
    configure_batch_sizes,
    cpu_dict,
    cpu_weight_swap,
    validate_valid_token_scale_cfg,
)
from rlinf.workers.actor.megatron_actor_worker import (
    MegatronActor,
)
from rlinf.workers.megatron_worker import DynamicMegatronBatchMixin
from rlinf.workers.rollout.session_server.assembly import receive_rollout_result


class MAMegatronActor(DynamicMegatronBatchMixin, MegatronActor):
    """The class for running the actor training using Megatron."""

    # Actor performs single-stage row-level FLOP balancing right before GPU
    # execution (in run_inference and run_training), avoiding redundant
    # group-level cross-DP image serialization inside get_step_batch.
    _balance_groups_in_get_step_batch: bool = False

    def __init__(
        self, cfg: DictConfig, placement: ModelParallelComponentPlacement, role="actor"
    ):
        super().__init__(cfg, placement, role)
        self._init_auto_scheduler(role)
        # Set by run_training for the duration of get_step_batch and read by
        # _receive_rollout_result.
        self._payload_channels: Optional[list[Channel]] = None
        self.is_dynamic_rollout_batch = self.cfg.agentloop.is_dynamic_rollout_batch
        assert self.is_dynamic_rollout_batch
        if self.cfg.algorithm.get("importance_sampling_fix", False):
            raise ValueError(
                "importance_sampling_fix is not supported for dynamic rollout batch"
            )
        self.placement = placement

        assert self.placement_mode in [
            PlacementMode.COLLOCATED,
            PlacementMode.DISAGGREGATED,
            PlacementMode.HYBRID,
        ], (
            "Multi-agent actor supports collocated, disaggregated, and hybrid "
            f"placement, got {self.placement_mode}"
        )
        loss_scales = self.cfg.algorithm.get("loss_scales", [])
        self.loss_scale_fns = get_loss_scales(loss_scales)
        self.pack_traj = self.cfg.actor.get("pack_traj", True)

    def _use_streaming_pipeline(
        self, placement: ModelParallelComponentPlacement
    ) -> bool:
        """MAMegatronActor gathers the full step batch instead of streaming chunks."""
        return False

    def _preserve_row_mean_under_dynamic_batch(self) -> bool:
        """Keep per-row normalization when row-level or pack-traj scaling is active."""
        if (self.cfg.get("critic") or {}).get("use_critic_model", False):
            return False
        return bool(self.cfg.algorithm.get("loss_scales")) or bool(
            self.cfg.actor.get("pack_traj", True)
        )

    def _receive_rollout_result(
        self, channel: Channel
    ) -> RolloutResult | DynamicRolloutResult:
        """Fetch one rollout result, assembling delivered groups.

        Overrides DynamicMegatronBatchMixin._receive_rollout_result, which
        is a plain channel.get(). When the session server is enabled, the
        rollout buffer puts a GroupDelivery on the channel instead of the
        group's data; it is assembled here, before get_step_batch balances
        the groups across data-parallel ranks and broadcasts them to the
        model-parallel ranks.
        """
        return receive_rollout_result(channel, self._payload_channels, self.cfg)

    def _restore_source_normalization(
        self, batch: DynamicActorBatch, scale_context: dict
    ) -> None:
        """Retain the original source-DP loss weights after early redistribution."""
        restore_source_dp_normalization(
            batch,
            scale_context,
            parallel_state.get_data_parallel_group(),
            self.torch_platform.current_device(),
        )

    def get_forward_step_func(self, loss_ctx: Optional[MicrobatchLossContext] = None):
        """Acquire the forward step function for the model."""

        def forward_output_and_loss_func(dataloader_iter, model):
            batch = next(dataloader_iter)

            rows = [
                row.to(self.torch_platform.current_device())
                for row in batch["input_ids"]
            ]
            lengths = [len(row) for row in rows]
            labels = [torch.cat((row[1:], row.new_zeros(1))) for row in rows]
            label, _ = preprocess_ragged_seqs(labels)
            active_indices = None
            if self.return_loss and "response_mask" in batch:
                # Training loss only consumes predictions aligned to response_mask;
                # build the shifted mask on CPU so active response indices avoid any
                # GPU->CPU sync and skip prompt/image/tool tokens in chunked LM head.
                shifted_response_cpu = [
                    torch.cat((mask[1:].bool().cpu(), torch.zeros(1, dtype=torch.bool)))
                    for mask in batch["response_mask"]
                ]
                label_mask_cpu, _ = preprocess_ragged_seqs(shifted_response_cpu)
                label_mask = label_mask_cpu.to(device=rows[0].device)
                if self.lm_head_chunk_size:
                    active_indices = (
                        label_mask_cpu.reshape(-1)
                        .nonzero(as_tuple=True)[0]
                        .to(device=rows[0].device)
                    )
            else:
                label_mask, _ = preprocess_ragged_seqs(
                    [torch.arange(n, device=rows[0].device) < n - 1 for n in lengths]
                )
            train_mtp = self.return_loss and getattr(self, "trains_mtp", False)
            mtp_mask = label_mask.to(dtype=torch.float32) if train_mtp else None
            module = unwrap_model(model)
            model_inputs = self.ragged_model_inputs(batch, module, rows)
            packed_params = model_inputs["packed_seq_params"]
            extra_forward = {
                key: value
                for key, value in model_inputs.items()
                if key
                not in (
                    "input_ids",
                    "attention_mask",
                    "position_ids",
                    "packed_seq_params",
                )
            }

            def logits_processor(logits, label, label_mask):
                assert logits.shape[:2] == label.shape[:2]
                assert label.shape == label_mask.shape

                if self.calculate_entropy:
                    entropy, log_probs = vocab_parallel_entropy_and_log_probs(
                        logits,
                        label,
                        calculate_entropy_loss=self.calculate_entropy_loss,
                    )
                    log_probs = log_probs.masked_fill(~label_mask, 0.0)
                    ret = {"log_probs": log_probs, "entropy": entropy}
                else:
                    log_probs = vocab_parallel_log_probs_from_logits(logits, label)
                    log_probs = log_probs.masked_fill(~label_mask, 0.0)
                    ret = {"log_probs": log_probs}

                return ret

            logits_processor_args = {"label": label, "label_mask": label_mask}
            if active_indices is not None:
                logits_processor_args["active_indices"] = active_indices
            output = self.custom_forward(
                model,
                model_inputs["input_ids"],
                model_inputs["attention_mask"],
                model_inputs["position_ids"],
                sequence_parallel=self.transformer_config.sequence_parallel,
                logits_processor=logits_processor,
                logits_processor_args=logits_processor_args,
                mtp_labels=label if train_mtp else None,
                mtp_loss_mask=mtp_mask,
                temperature=self.cfg.algorithm.sampling_params.temperature,
                packed_seq_params=packed_params,
                lm_head_chunk_size=self.lm_head_chunk_size,
                calculate_entropy=(
                    self.calculate_entropy if self.lm_head_chunk_size else False
                ),
                **extra_forward,
            )

            if module.post_process:
                output_rows = {
                    key: postprocess_ragged_seqs(value, packed_params, lengths)
                    for key, value in output.items()
                }
                if not self.return_loss:
                    logprob_rows = [
                        align_next_token_scores(row).detach().cpu()
                        for row in output_rows["log_probs"]
                    ]
                    # Megatron inspects the tensor device before collecting non-loss data.
                    return (
                        output["log_probs"],
                        lambda output, non_loss_data=True: logprob_rows,
                    )
                width = self.cfg.actor.model.encoder_seq_length
                output = DynamicRolloutResult.materialize_actor_batch(
                    output_rows, width, 0, rows[0].device
                )
                batch = DynamicRolloutResult.materialize_actor_batch(
                    {
                        key: batch[key]
                        for key in (
                            "advantages",
                            "loss_scales",
                            "response_mask",
                            "rollout_logprobs",
                            "recomputed_logprobs",
                            "ref_logprobs",
                        )
                        if key in batch
                    },
                    width,
                    self.tokenizer.eos_token_id,
                    rows[0].device,
                )

            if not self.return_loss:

                def id_func(output, non_loss_data=True):
                    return output

                return output, id_func

            def loss_func(output):
                curr_logprobs = align_next_token_scores(output["log_probs"])

                advantages = batch["advantages"]
                advantages *= batch["loss_scales"]
                # Prefer recomputed_logprobs, fallback to rollout_logprobs
                old_logprobs = batch.get("recomputed_logprobs")
                if old_logprobs is None:
                    old_logprobs = batch["rollout_logprobs"]
                ref_logprobs = None
                if "ref_logprobs" in batch:
                    ref_logprobs = batch["ref_logprobs"]

                mask = batch["response_mask"]
                loss_agg_func = (
                    loss_ctx.agg_func if loss_ctx is not None else self.loss_agg_func
                )

                loss, metrics_data = policy_loss(
                    **build_policy_loss_kwargs(
                        task_type=self.cfg.runner.task_type,
                        algorithm_cfg=self.cfg.algorithm,
                        loss_agg_func=loss_agg_func,
                        logprobs=curr_logprobs,
                        old_logprobs=old_logprobs,
                        advantages=advantages,
                        loss_mask=mask,
                        clip_ratio_low=self.clip_ratio_low,
                        clip_ratio_high=self.clip_ratio_high,
                        clip_ratio_c=self.clip_ratio_c,
                        ref_logprobs=ref_logprobs,
                        rollout_logprobs=batch.get("rollout_logprobs"),
                    )
                )

                entropy_loss = torch.zeros(1, device=loss.device)
                if self.calculate_entropy:
                    entropy = align_next_token_scores(output["entropy"])
                    entropy_loss = loss_agg_func(entropy, mask)
                    if self.calculate_entropy_loss:
                        loss = loss - self.cfg.algorithm.entropy_bonus * entropy_loss

                kl_loss = torch.tensor(0.0, device=loss.device)
                if self.kl_beta > 0 and ref_logprobs is not None:
                    kld = kl_penalty(curr_logprobs, ref_logprobs, self.kl_penalty_type)
                    kl_loss = loss_agg_func(kld * batch["loss_scales"], mask)
                    loss = loss + kl_loss * self.kl_beta

                loss = self._apply_early_stop_imp_ratio(loss, metrics_data)

                metrics_data.update(
                    {
                        "actor/entropy_loss": entropy_loss.detach(),
                        "actor/kl_loss": kl_loss.detach(),
                    }
                )
                loss = self._apply_microbatch_loss_scale(
                    loss, metrics_data, mask, loss_ctx
                )
                metrics_data["actor/final_loss"] = loss.detach()
                metrics_data["actor/dp_real_row_ratio"] = torch.tensor(
                    loss_ctx.dp_real_row_ratio if loss_ctx is not None else 1.0,
                    device=loss.device,
                    dtype=torch.float32,
                )

                self._reduce_microbatch_metrics(metrics_data, mask, loss_ctx)

                return loss, metrics_data

            return output, loss_func

        return forward_output_and_loss_func

    @staticmethod
    def _apply_max_token_staleness_mask(
        batch: DynamicActorBatch,
        rollout_results: list[DynamicRolloutResult],
        version: Optional[int],
        max_token_staleness: Optional[int],
    ) -> tuple[int, int]:
        """Mask response tokens whose generating policy version exceeds ``max_token_staleness``.

        Supports both exact per-token ``rollout_weight_versions`` (when
        ``rollout.record_token_weight_versions=True``) and per-row
        ``version_end`` fallback. Tokens remain in ``input_ids`` as context
        while their ``response_mask`` entries are zeroed so stale off-policy
        prefixes contribute no gradient.
        """
        if version is None or max_token_staleness is None:
            return 0, 0
        response_masks = batch.get("response_mask")
        if not response_masks:
            return 0, 0
        masked_tokens = 0
        total_tokens = 0
        row_idx = 0
        for res in rollout_results:
            if res is None:
                continue
            extra_turn = getattr(res, "extra_fields_turn", None) or {}
            token_versions_rows = extra_turn.get("rollout_weight_versions")
            version_ends = getattr(res, "version_end", None)
            for turn_idx in range(res.num_sequence):
                if row_idx >= len(response_masks):
                    break
                mask = response_masks[row_idx]
                row_idx += 1
                active_positions = mask.nonzero(as_tuple=True)[0]
                n_active = int(active_positions.numel())
                total_tokens += n_active
                if n_active == 0:
                    continue
                if token_versions_rows is not None and token_versions_rows[turn_idx] is not None:
                    tok_vers = token_versions_rows[turn_idx]
                    if len(tok_vers) == n_active:
                        stale = torch.tensor(
                            [version - int(v) > max_token_staleness for v in tok_vers],
                            dtype=torch.bool,
                            device=mask.device,
                        )
                        if stale.any():
                            masked_tokens += int(stale.sum().item())
                            mask[active_positions[stale]] = False
                        continue
                    prompt_len = int(res.prompt_lengths[turn_idx])
                    resp_len = int(res.response_lengths[turn_idx])
                    if len(tok_vers) == resp_len:
                        stale_span = torch.tensor(
                            [version - int(v) > max_token_staleness for v in tok_vers],
                            dtype=torch.bool,
                            device=mask.device,
                        )
                        before = int(mask[prompt_len : prompt_len + resp_len].sum().item())
                        mask[prompt_len : prompt_len + resp_len] &= ~stale_span
                        after = int(mask[prompt_len : prompt_len + resp_len].sum().item())
                        masked_tokens += before - after
                        continue
                if version_ends is not None and turn_idx < len(version_ends):
                    v_end = version_ends[turn_idx]
                    if v_end is not None and version - int(v_end) > max_token_staleness:
                        masked_tokens += n_active
                        mask.fill_(False)
        return masked_tokens, total_tokens

    def prepare_step_batch(
        self,
        input_channel: Channel,
        payload_channels: Optional[list[Channel]] = None,
    ) -> None:
        """Fetch and prepare the step batch on CPU so it can overlap with rollout offload.

        Performs only channel I/O, multimodal payload assembly, CPU Gloo
        broadcasts, and CPU advantage calculation — zero GPU memory allocation.
        The prepared result is consumed by the subsequent :meth:`run_training`.
        """
        import time as _time

        _t0 = _time.perf_counter()
        self._payload_channels = payload_channels
        try:
            batch, rollout_results = self.get_step_batch(input_channel)
        finally:
            self._payload_channels = None
        assert "recomputed_logprobs" in batch or "rollout_logprobs" in batch
        batch = self.compute_advantages_and_returns(batch)
        self._prepared_step_batch = (
            batch,
            rollout_results,
            _time.perf_counter() - _t0,
        )

    def run_training(
        self,
        input_channel: Channel,
        version: Optional[int] = None,
        payload_channels: Optional[list[Channel]] = None,
    ):
        """Run the training loop for the actor.

        Args:
            input_channel: The channel to read rollout results from.
            version: Weight version the actor had loaded at step start, used
                for staleness statistics; None skips them (synchronous
                training passes no version).
            payload_channels: The payload channels for groups delivered as
                payload refs instead of inline results; held for the
                duration of fetching this step's batch.
        """
        import time as _time

        _t_start = _time.perf_counter()
        prepared = getattr(self, "_prepared_step_batch", None)
        if prepared is not None:
            self._prepared_step_batch = None
            batch, rollout_results, _get_batch_s = prepared
            _t_got_batch = _time.perf_counter()
        else:
            self._payload_channels = payload_channels
            try:
                batch, rollout_results = self.get_step_batch(input_channel)
            finally:
                self._payload_channels = None
            _t_got_batch = _time.perf_counter()
            _get_batch_s = _t_got_batch - _t_start
            assert "recomputed_logprobs" in batch or "rollout_logprobs" in batch
            batch = self.compute_advantages_and_returns(batch)
        fixed_ppo_targets = self.cfg.critic.get("use_critic_model", False)
        max_token_staleness = self.cfg.algorithm.get("max_token_staleness", None)
        _stale_masked, _stale_total = self._apply_max_token_staleness_mask(
            batch, rollout_results, version, max_token_staleness
        )
        batch["loss_scales"] = [
            mask.to(dtype=torch.float32) for mask in batch["response_mask"]
        ]
        # Advantage normalization
        if self.cfg.algorithm.normalize_advantages and not fixed_ppo_targets:
            assert False, "not implemented in multi-agent"
            mask = batch["response_mask"][:, -self.response_len :]
            batch["advantages"] = masked_normalization(
                batch["advantages"],
                mask,
                group=parallel_state.get_data_parallel_group(),
            )

        # metrics
        rollout_metrics_group = self.get_rollout_metrics_group(batch)
        rollout_metrics = self._compute_rollout_metrics(batch, rollout_metrics_group)
        staleness_metrics = compute_dp_staleness_metrics(
            rollout_results, version, rollout_metrics_group
        )
        if staleness_metrics is not None:
            if rollout_metrics is None:
                rollout_metrics = {}
            rollout_metrics.update(staleness_metrics)

        # pack traj
        dp_world_size = parallel_state.get_data_parallel_world_size()
        # Use full-step trajectory count (rollout_batch_size * group_size) so
        # Megatron's per-minibatch average over S_pad / n_minibatches microbatches
        # does not introduce an unintended extra factor of n_minibatches.
        scale_context = {
            "folding_scale": [],
            "enable_scale_of_group": False,
            "actor_global_batch_size": (
                self.cfg.data.rollout_batch_size
                * self.cfg.algorithm.get("group_size", 1)
            ),
            "data_parallel_world_size": dp_world_size,
            "uneven_dp_groups": self.cfg.data.rollout_batch_size % dp_world_size != 0,
        }
        use_valid_token_scale = validate_valid_token_scale_cfg(self.cfg.algorithm)
        for loss_scale_fn in self.loss_scale_fns:
            batch = loss_scale_fn(scale_context, batch)
        if self.pack_traj:
            batch = DynamicRolloutResult.pack_traj_batch(scale_context, batch)
            if fixed_ppo_targets or use_valid_token_scale:
                # Uniform token-weighted objectives weight action tokens equally across folded turns.
                batch["loss_scales"] = [mask.float() for mask in batch["response_mask"]]
        self._restore_source_normalization(batch, scale_context)
        idx_to_traj = list(batch.get("idx_to_traj", []))
        for key in list(batch.keys()):
            if key == "idx_to_traj" or key.startswith("extra:"):
                batch.pop(key, None)

        # Must be called after batch is retrieved, which is when rollout has stopped
        # Otherwise, loading model might cause OOM
        _t_pre_onload = _time.perf_counter()
        self._load_weight_and_optimizer()
        self._training_setup()
        _t_post_onload = _time.perf_counter()

        # Exact token & quadratic seqlen statistics for accurate MFU telemetry
        _local_tok_sum = float(sum(len(s) for s in batch["input_ids"]))
        _local_quad_sum = float(sum(len(s) * len(s) for s in batch["input_ids"]))
        _local_resp_tok_sum = float(sum(int(m.sum().item()) for m in batch["response_mask"]))

        group_size = int(self.cfg.algorithm.get("group_size", 1))
        dp_rank = parallel_state.get_data_parallel_rank()
        step_seed = (
            int(self.cfg.actor.seed)
            + int(version if version is not None else getattr(self, "_train_step_counter", 0)) * 1009
            + dp_rank
        )
        self._train_step_counter = getattr(self, "_train_step_counter", 0) + 1
        use_group_split = (
            len(idx_to_traj) == len(batch["input_ids"])
            and len({int(t) // max(group_size, 1) for t in idx_to_traj})
            >= self.num_train_steps
        )
        dp_group = parallel_state.get_data_parallel_group()
        if (
            dp_group is not None
            and torch.distributed.is_initialized()
            and dp_world_size > 1
        ):
            # All DP ranks must agree on the split path before running per-minibatch
            # collectives; otherwise uneven group counts (e.g. rollout_batch_size not
            # divisible by dp_world_size) cause half the ranks to enter
            # partition_group_minibatches and half to enter _pad_ragged_rows, producing
            # mismatched microbatch counts per minibatch and an NCCL deadlock.
            agree = torch.tensor(
                1 if use_group_split else 0,
                dtype=torch.int32,
                device=self.torch_platform.current_device(),
            )
            torch.distributed.all_reduce(
                agree,
                op=torch.distributed.ReduceOp.MIN,
                group=dp_group,
            )
            use_group_split = bool(agree.item())
        batch["_is_real_row"] = torch.ones(len(batch["input_ids"]), dtype=torch.int64)
        if use_group_split:
            from rlinf.data.schema.actor_batch import partition_group_minibatches

            global_batches = partition_group_minibatches(
                batch,
                idx_to_traj=idx_to_traj,
                group_size=group_size,
                num_splits=self.num_train_steps,
                shuffle=self.cfg.algorithm.get("shuffle_rollout", True),
                shuffle_seed=step_seed,
                micro_batch_size=self.role_cfg.micro_batch_size,
                dp_group=dp_group,
                device=self.torch_platform.current_device(),
                min_row_len=self._dummy_row_len(),
            )
        else:
            batch = self._pad_ragged_rows(batch)
            global_batches = get_iterator_k_split(
                batch,
                num_splits=self.num_train_steps,
                shuffle=self.cfg.algorithm.get("shuffle_rollout", True),
                shuffle_seed=step_seed,
            )

        if self.use_profiler:
            self.profiler.init_fwd_bwd_schedule(self.cfg.algorithm.n_minibatches)

        # Global batch iterations
        with self.worker_timer("run_training"):
            training_metrics_list = []
            for idx, global_batch in enumerate(global_batches):
                dp_balance_metrics: dict[str, float] = {}
                if (
                    getattr(self, "enable_dp_load_balance", False)
                    and dp_world_size > 1
                    and dp_group is not None
                    and torch.distributed.is_initialized()
                ):
                    with self.worker_timer("row_dp_balance"):
                        global_batch, balance_plan = self._balance_batch_across_dp(
                            global_batch,
                            dp_group,
                            equal_size=not self.enable_dynamic_batch_size,
                            divisor=self.cfg.actor.micro_batch_size,
                            pad_rows=True,
                        )
                    role = getattr(self, "role", "actor")
                    dp_balance_metrics = {
                        f"{role}/dp_balance/{k}": v
                        for k, v in balance_plan.metrics.items()
                    }
                assert len(global_batch["input_ids"]) > 0, (
                    "Dynamic DP load balancing must produce nonempty actor minibatches."
                )
                global_batch_size_per_dp = len(global_batch["input_ids"])
                dp_size = parallel_state.get_data_parallel_world_size()
                configure_batch_sizes(
                    rank=torch.distributed.get_rank(),
                    mbs=self.cfg.actor.micro_batch_size,
                    gbs=global_batch_size_per_dp * dp_size,
                    dp=dp_size,
                )
                num_microbatches = get_num_microbatches()
                assert (
                    num_microbatches * self.cfg.actor.micro_batch_size
                    == global_batch_size_per_dp
                )
                training_metrics = self.training_step(global_batch)
                if dp_balance_metrics:
                    training_metrics.update(dp_balance_metrics)
                training_metrics_list.append(training_metrics)

        # Gather weights if overlap_param_gather before the next weight sync
        _t_pre_gather = _time.perf_counter()
        self._gather_weights_among_dp()
        _t_post_gather = _time.perf_counter()

        # Record DP-synchronized max phase timings + exact global token sums so
        # all DP ranks agree and M4 MFU/TPM metrics are exact.
        if training_metrics_list:
            role = getattr(self, "role", "actor")
            _phase_device = (
                "cpu"
                if dp_group is None
                or not torch.distributed.is_initialized()
                or torch.distributed.get_backend(dp_group) == "gloo"
                else self.torch_platform.current_device()
            )
            _phase_max = torch.tensor(
                [
                    _get_batch_s,
                    _t_pre_onload - _t_got_batch,
                    _t_post_onload - _t_pre_onload,
                    _t_post_gather - _t_pre_gather,
                ],
                dtype=torch.float64,
                device=_phase_device,
            )
            _tok_sums = torch.tensor(
                [
                    _local_tok_sum,
                    _local_quad_sum,
                    _local_resp_tok_sum,
                    float(_stale_masked),
                    float(_stale_total),
                ],
                dtype=torch.float64,
                device=_phase_device,
            )
            if (
                dp_group is not None
                and torch.distributed.is_initialized()
                and dp_world_size > 1
            ):
                torch.distributed.all_reduce(
                    _phase_max, op=torch.distributed.ReduceOp.MAX, group=dp_group
                )
                torch.distributed.all_reduce(
                    _tok_sums, op=torch.distributed.ReduceOp.SUM, group=dp_group
                )
            extra_step_metrics = {
                f"{role}/phase/get_batch_s": _phase_max[0].item(),
                f"{role}/phase/prep_adv_s": _phase_max[1].item(),
                f"{role}/phase/onload_s": _phase_max[2].item(),
                f"{role}/phase/gather_weights_s": _phase_max[3].item(),
                f"{role}/train_total_tokens": _tok_sums[0].item(),
                f"{role}/train_quad_seqlen_sum": _tok_sums[1].item(),
                f"{role}/train_resp_tokens": _tok_sums[2].item(),
            }
            if max_token_staleness is not None:
                stale_total_global = _tok_sums[4].item()
                extra_step_metrics[f"{role}/stale_token_masked_ratio"] = (
                    _tok_sums[3].item() / stale_total_global
                    if stale_total_global > 0
                    else 0.0
                )
            training_metrics_list[-1].update(extra_step_metrics)

        if fixed_ppo_targets:
            clear_memory()

        return rollout_metrics, training_metrics_list

    @staticmethod
    def _need_mp_broadcast() -> bool:
        return (
            parallel_state.get_tensor_model_parallel_world_size() > 1
            or parallel_state.get_pipeline_model_parallel_world_size() > 1
            or parallel_state.get_context_parallel_world_size() > 1
        )

    def _broadcast_from_data_io(self, payload):
        """Broadcast an object from each DP's data-I/O rank to its MP/CP peers."""
        payload = self.broadcast(
            payload,
            groups=[(self._group_name, parallel_state._MODEL_PARALLEL_GLOBAL_RANKS)],
        )
        payload = self.broadcast(
            payload,
            groups=[(self._group_name, parallel_state._CONTEXT_PARALLEL_GLOBAL_RANKS)],
        )
        return payload

    def _balance_batch_across_dp(
        self,
        batch: DynamicActorBatch,
        dp_group: torch.distributed.ProcessGroup,
        *,
        equal_size: bool,
        divisor: int,
        pad_rows: bool,
    ) -> tuple[DynamicActorBatch, DynamicDPBalancePlan]:
        """Rebalance real sequence rows across DP ranks by FLOP cost."""
        need_mp_bcast = self._need_mp_broadcast()
        if not need_mp_bcast or self.is_data_io_rank:
            result = balance_dynamic_actor_batch(
                batch,
                dp_group,
                balance_by_flops=True,
                flop_hidden_coeff=self._flop_hidden_coeff(),
                equal_size=equal_size,
                divisor=divisor,
                min_row_len=self._dummy_row_len(),
                pad_rows=pad_rows,
                return_plan=True,
            )
        else:
            result = None
        if need_mp_bcast:
            result = self._broadcast_from_data_io(result)
        return result

    def _unbalance_row_outputs_across_dp(
        self,
        rows: list[torch.Tensor],
        plan: DynamicDPBalancePlan,
        dp_group: torch.distributed.ProcessGroup,
    ) -> list[torch.Tensor]:
        """Restore balanced forward-only per-row outputs back to their owner DP ranks."""
        need_mp_bcast = self._need_mp_broadcast()
        if not need_mp_bcast or self.is_data_io_rank:
            restored = unbalance_dynamic_row_tensors(rows, plan, dp_group)
        else:
            restored = None
        if need_mp_bcast:
            restored = self._broadcast_from_data_io(restored)
        return restored

    def _compute_rollout_metrics(self, batch, rollout_metrics_compute_data_group):
        if rollout_metrics_compute_data_group is None:
            return None

        rollout_metrics, total_prompt_lengths, total_decode_lengths = (
            compute_rollout_metrics_dynamic(
                batch,
                self.cfg.data.max_prompt_length,
                self.response_len,
                rollout_metrics_compute_data_group,
            )
        )

        rollout_metrics = cpu_dict(rollout_metrics)

        if self.cfg.actor.get("calculate_flops", False):
            rollout_tflops = self.flops_calculator.flops_generate(
                total_prompt_lengths, total_decode_lengths
            )
            rollout_tflops = rollout_tflops.float().sum().item() / 1e12
            inference_tflops = self.flops_calculator.flops_inference(
                total_prompt_lengths + total_decode_lengths
            )
            inference_tflops = inference_tflops.float().sum().item() / 1e12

            rollout_metrics.update(
                {
                    "rollout_tflops": rollout_tflops,
                    "inference_tflops": inference_tflops,
                    "training_tflops": inference_tflops * 3,  # factor
                }
            )
        return rollout_metrics

    def run_inference(
        self,
        input_channel: Channel,
        output_channel: Channel,
        compute_ref_logprobs: bool,
    ):
        """
        Compute prev/ref logprobs using the actor Model's forward.
        Override to handle DynamicRolloutResult which has different structure.
        Args:
            input_channel: The input channel to read from.
            output_channel: The output channel to send results to.
            compute_ref_logprobs: Whether to compute reference logprobs.
        """
        batch, results = self.get_step_batch(input_channel)
        self._load_weight_and_optimizer()
        with self.worker_timer():
            balance_plan: Optional[DynamicDPBalancePlan] = None
            dp_group = None
            infer_batch = batch
            if (
                getattr(self, "enable_dp_load_balance", False)
                and torch.distributed.is_initialized()
            ):
                dp_group = parallel_state.get_data_parallel_group()
                dp_world_size = parallel_state.get_data_parallel_world_size()
                if dp_group is not None and dp_world_size > 1:
                    infer_batch = {
                        k: batch[k]
                        for k in (
                            "input_ids",
                            "attention_mask",
                            "position_ids",
                            "multi_modal_inputs",
                        )
                        if k in batch
                    }
                    with self.worker_timer("row_dp_balance"):
                        infer_batch, balance_plan = self._balance_batch_across_dp(
                            infer_batch,
                            dp_group,
                            equal_size=not getattr(
                                self, "enable_dynamic_batch_size", False
                            ),
                            divisor=1,
                            pad_rows=False,
                        )
            probabilities = self.inference_step(infer_batch)
            reference = None
            if compute_ref_logprobs:
                assert self.ref_policy_state_dict is not None, (
                    "ref_policy_state_dict must be set to compute ref_logprobs"
                )
                with cpu_weight_swap(self.model[0], self.ref_policy_state_dict):
                    reference = self.inference_step(infer_batch)
            if balance_plan is not None and balance_plan.did_rebalance:
                with self.worker_timer("row_dp_unbalance"):
                    probabilities = self._unbalance_row_outputs_across_dp(
                        probabilities, balance_plan, dp_group
                    )
                    if reference is not None:
                        reference = self._unbalance_row_outputs_across_dp(
                            reference, balance_plan, dp_group
                        )
        offset = 0
        for result in results:
            end = offset + result.num_sequence
            result.recomputed_logprobs = probabilities[offset:end]
            if reference is not None:
                result.ref_logprobs = reference[offset:end]
            self.put_result(result, output_channel)
            offset = end
        self.scheduler_offload_sync()

    # Advantages and returns
    def compute_advantages_and_returns(
        self, batch: DynamicActorBatch
    ) -> DynamicActorBatch:
        """Compute the advantages and returns.

        Args:
            batch: Real-length token rows and per-sequence metadata.
        """
        if self.cfg.critic.get("use_critic_model", False):
            assert batch.get("advantages") is not None, (
                "Critic-owned PPO advantages are missing from the actor batch."
            )
            return batch
        with self.worker_timer():
            if batch.get("advantages") is None:
                advantages, _ = calculate_adv_and_returns(
                    **build_dynamic_advantage_kwargs(
                        batch,
                        self.cfg.algorithm,
                        task_type=self.cfg.runner.task_type,
                        device=self.torch_platform.current_device(),
                        kl_beta=self.cfg.algorithm.get("reinpp_kl_beta", 0.0),
                        kl_penalty_type=self.kl_penalty_type,
                        sequence_length=self.cfg.actor.model.encoder_seq_length,
                    )
                )
                batch["advantages"] = [row.cpu() for row in advantages]
        return batch
