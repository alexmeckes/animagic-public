"""Soft implicit-field agreement; coordinates and teachers are inferred priors."""
import torch
import torch.nn.functional as F


def field_divergence(student, teacher):
    # Bernoulli KL, zero for matching fields. This is not signed-distance error.
    student,teacher=student.float(),teacher.float()
    probability=teacher.sigmoid()
    return (F.binary_cross_entropy_with_logits(student,probability,reduction='none')-
            F.binary_cross_entropy_with_logits(teacher,probability,reduction='none')).mean()


def project_delta_(delta,limit):
    with torch.no_grad():
        rms=delta.square().mean(dim=(-2,-1),keepdim=True).sqrt()
        delta.mul_((limit/rms.clamp_min(1e-12)).clamp_max(1))
