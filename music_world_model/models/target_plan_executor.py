"""Target-aligned plan interface using the existing residual executor weights.

The query is a condition, not an output skip connection. There are no new
parameters. Old checkpoints keep their original executor unless this explicit
interface variant is selected and saved.
"""
import torch

from .plan_conditioned_dynamics import PlanConditionedLatentDynamics, RolloutOutput


class TargetPlanExecutor(PlanConditionedLatentDynamics):
    def rollout(self, latent_seq, control_seq, future_controls, plan, *,
                context_slow_override=None, future_slow_override=None, return_output=False):
        count = future_controls.shape[1]
        if plan.member_plan.shape != (len(latent_seq), count, 8+self.core.latent_dim):
            raise ValueError('One member plan per target segment is required')
        z,u = self.condition_context(latent_seq,control_seq,plan)
        controls = self.condition_future_controls(future_controls,plan)
        slow,raw = self.build_slow_conditions(plan,context_len=z.shape[1],target_len=count)
        if context_slow_override is not None:
            slow = context_slow_override
        used = raw if future_slow_override is None else future_slow_override
        adapted,_ = self.adapt_future_slow(used,slow,plan)
        outputs=[]
        for k in range(count):
            predicted = self.core(z,u,slow,controls[:,k],
                target_latent=plan.member_plan[:,k,8:],
                target_slow=None if adapted is None else adapted[:,k])['pred_latent']
            outputs.append(predicted)
            z=torch.cat([z[:,1:],predicted[:,None]],dim=1)
            if u is not None:
                u=torch.cat([u[:,1:],controls[:,k:k+1]],dim=1)
            if slow is not None and adapted is not None:
                slow=torch.cat([slow[:,1:],adapted[:,k:k+1]],dim=1)
        # Preserve the historical post-rollout horizon bias in this comparison.
        prediction=torch.stack(outputs,dim=1)
        prediction=prediction+.05*self.horizon_latent_bias(self._resample_plan(plan.horizon_plan,count))
        if return_output:
            return RolloutOutput(pred_latents=prediction,raw_slow=raw,pre_adapter_slow=used,
                adapted_slow=adapted,controls=controls,planner_output=plan,recovery_diagnostics=None)
        return prediction
