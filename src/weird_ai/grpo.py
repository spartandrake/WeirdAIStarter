"""
Mini-GRPO utilities for Weird AI.

This advanced lesson adds the missing reinforcement learning step to the course.
It is educational, not production GRPO. It omits KL penalties, clipped ratios,
reference models, checkpointing, and distributed rollout collection.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Protocol
import torch

GenerationFunction = Callable[..., str]
EvaluationFunction = Callable[[str], dict]

class PolicyModelLike(Protocol):
    def parameters(self): ...

@dataclass
class Rollout:
    prompt: str
    text: str
    evaluation: dict
    reward: float
    advantage: float
    logprob: float
    index: int

@dataclass
class MiniGRPOResult:
    prompt: str
    rollouts: list[Rollout]
    loss: float
    reward_average: float
    advantage_average: float
    optimizer_step_completed: bool
    metadata: dict[str, Any] = field(default_factory=dict)

def extract_reward(evaluation: dict, score_key: str = "overall_score") -> float:
    """Extract a reward from an evaluation dictionary. Missing/invalid rewards become 0.0."""
    # TODO: read score_key, convert to float, return 0.0 on failure.
    reward = evaluation.get(score_key, 0.0)
    try:
        return float(reward)
    except (ValueError, TypeError):
        return 0.0

def compute_group_advantages(rewards: Iterable[float], *, normalize: bool=False, epsilon: float=1e-8) -> list[float]:
    """Compute group-relative advantages: reward - mean(rewards)."""
    # TODO: handle empty input, subtract group mean, optionally divide by population std + epsilon.
    rewards_list = list(rewards)
    if not rewards_list:
        return []
    mean_reward = sum(rewards_list) / len(rewards_list)
    advantages = [r - mean_reward for r in rewards_list]
    if normalize:
        std_reward = (sum((r - mean_reward) ** 2 for r in rewards_list) / len(rewards_list)) ** 0.5
        advantages = [a / (std_reward + epsilon) for a in advantages]
    return advantages

def generate_rollouts(prompt: str, generation_func: GenerationFunction, *, num_rollouts: int=4,
                      temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                      **kwargs: Any) -> list[str]:
    """Generate multiple rollouts from the same prompt."""
    # TODO: validate num_rollouts >= 1, call generation_func repeatedly, forward sampling args.
    if num_rollouts < 1:
        raise ValueError("num_rollouts must be at least 1.")
    rollouts = []
    for _ in range(num_rollouts):
        text = generation_func(prompt=prompt, temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens, **kwargs)
        rollouts.append(text)
    return rollouts

def evaluate_rollouts(texts: list[str], evaluation_func: EvaluationFunction, *, score_key: str="overall_score") -> tuple[list[dict], list[float]]:
    """Evaluate rollout texts and extract rewards."""
    # TODO: evaluate each text and extract rewards.
    evaluations = []
    rewards = []
    for text in texts:
        evaluation = evaluation_func(text)
        evaluations.append(evaluation)
        reward = extract_reward(evaluation, score_key=score_key)
        rewards.append(reward)
    return evaluations, rewards

def sequence_logprob_from_token_logprobs(token_logprobs: torch.Tensor, *, reduction: str="mean") -> torch.Tensor:
    """Convert token log probabilities into a scalar sequence log probability."""
    # TODO: support reduction='sum' and reduction='mean'; reject others.
    if reduction == "sum":
        return token_logprobs.sum(dim=-1)
    elif reduction == "mean":
        return token_logprobs.mean(dim=-1)
    else:
        raise ValueError("Invalid reduction. Use 'sum' or 'mean'.")

def selected_token_logprobs(logits: torch.Tensor, target_token_ids: torch.Tensor) -> torch.Tensor:
    """Compute log probabilities of selected target tokens."""
    # TODO: validate shapes, log_softmax logits, gather selected token logprobs.
    if logits.shape[:-1] != target_token_ids.shape:
        raise ValueError("Logits and target_token_ids must have compatible shapes.")
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    selected_logprobs = log_probs.gather(dim=-1, index=target_token_ids.unsqueeze(-1)).squeeze(-1)
    return selected_logprobs
    

def compute_policy_gradient_loss(logprobs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """Compute educational policy-gradient loss: -(advantages * logprobs).mean()."""
    # TODO: validate matching shapes, move advantages to logprobs dtype/device, compute loss.
    if logprobs.shape != advantages.shape:
        raise ValueError("logprobs and advantages must have the same shape.")
    advantages = advantages.to(dtype=logprobs.dtype, device=logprobs.device)
    loss = -(advantages * logprobs).mean()
    return loss

def compute_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute average entropy from logits."""
    # TODO: probs=softmax, log_probs=log_softmax, entropy=-(probs*log_probs).sum(dim=-1).mean().
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1).mean()
    return entropy

def build_rollout_records(prompt: str, texts: list[str], evaluations: list[dict], rewards: list[float], advantages: list[float], logprobs: list[float]) -> list[Rollout]:
    """Package rollout information into Rollout dataclasses."""
    # TODO: validate list lengths, build Rollout objects indexed from 1.
    if not (len(texts) == len(evaluations) == len(rewards) == len(advantages) == len(logprobs)):
        raise ValueError("All input lists must have the same length.")
    return [Rollout(prompt=prompt, text=text, evaluation=evaluation, reward=reward, advantage=advantage, logprob=logprob, index=i)
            for i, (text, evaluation, reward, advantage, logprob) in enumerate(zip(texts, evaluations, rewards, advantages, logprobs), start=1)]

def mini_grpo_update(*, prompt: str, model: PolicyModelLike, optimizer: torch.optim.Optimizer,
                     generation_func: GenerationFunction, evaluation_func: EvaluationFunction,
                     logprob_func: Callable[[str, str], torch.Tensor], num_rollouts: int=4,
                     score_key: str="overall_score", normalize_advantages: bool=False,
                     temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                     gradient_clip_norm: Optional[float]=None, **kwargs: Any) -> MiniGRPOResult:
    """Run one educational mini-GRPO update."""
    # TODO: generate, evaluate, compute advantages, compute differentiable logprobs, compute loss,
    # zero_grad/backward/optional clip/optimizer.step, return MiniGRPOResult.
    texts = generate_rollouts(prompt, generation_func, num_rollouts=num_rollouts,
                              temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens, **kwargs)
    evaluations, rewards = evaluate_rollouts(texts, evaluation_func, score_key=score_key)
    advantages = compute_group_advantages(rewards, normalize=normalize_advantages)
    logprob_tensors = [logprob_func(prompt, text) for text in texts]
    logprobs = torch.stack(logprob_tensors)
    advantages_tensor = torch.tensor(advantages, dtype=logprobs.dtype, device=logprobs.device)
    loss = compute_policy_gradient_loss(logprobs=logprobs, advantages=advantages_tensor)
    optimizer.zero_grad()
    loss.backward()
    if gradient_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
    optimizer.step()
    build_rollouts = build_rollout_records(prompt, texts=texts, evaluations=evaluations, rewards=rewards, advantages=advantages, logprobs=logprobs.detach().tolist())
    return MiniGRPOResult(prompt=prompt, rollouts=build_rollouts, loss=loss.item(), reward_average=sum(rewards)/len(rewards), advantage_average=sum(advantages)/len(advantages), optimizer_step_completed=True, metadata={"num_rollouts": num_rollouts, "temperature": temperature, "top_p": top_p, "max_new_tokens": max_new_tokens, "normalize_advantages": normalize_advantages, "gradient_clip_norm": gradient_clip_norm})

def summarize_mini_grpo_result(result: MiniGRPOResult) -> str:
    """Create a readable summary of one mini-GRPO update."""
    # TODO: include prompt, loss, avg reward/advantage, rollout details, optimizer status.
    lines = [
        f"Prompt: {result.prompt}",
        f"Loss: {result.loss:.4f}",
        f"Average reward: {result.reward_average:.3f}",
        f"Average advantage: {result.advantage_average:.3f}",
        f"Optimizer step completed: {result.optimizer_step_completed}",
        "Rollouts:",
    ]
    for r in result.rollouts:
        lines.append(f"  #{r.index}: reward={r.reward:.3f} advantage={r.advantage:+.3f} logprob={r.logprob:.3f} | {r.text[:60]!r}")
    return "\n".join(lines)