"""Memory scoring; geometry reconstruction and registration precede this interface."""
import math

from ._memory_baseline import jaccard_score, f1_score


def score_distance_statistics(*, within_observation, within_revisit,
                              observation_to_revisit, revisit_to_observation):
    values = (within_observation, within_revisit,
              observation_to_revisit, revisit_to_observation)
    if any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError('Nearest-neighbor distances must be finite and nonnegative')
    retention = jaccard_score(within_observation, observation_to_revisit)
    anti_hallucination = jaccard_score(within_revisit, revisit_to_observation)
    return {
        'wA': within_observation, 'wB': within_revisit,
        'a2b_mean': observation_to_revisit, 'b2a_mean': revisit_to_observation,
        'memory_score': retention, 'anti_hallu_score': anti_hallucination,
        'combined_score': f1_score(retention, anti_hallucination),
        'protocol': 'memory-default-fs3-no-penalty-v1',
    }


def score_subject_memory(raw_score):
    """Normalize a validated Qwen subject rating without pairwise rescoring."""
    if isinstance(raw_score, bool) or not isinstance(raw_score, int) or not 1 <= raw_score <= 10:
        raise ValueError('A validated integer VLM score from 1 to 10 is required')
    return round((raw_score - 1) / 9, 4)

def combine_memory_scores(scene_score, subject_score, *, full_control):
    """Single-case TPV contribution, for the common controlled/scoreable cohort."""
    if full_control not in (0,1):
        raise ValueError('Sliding control decision must be 0 or 1')
    if full_control==0:
        return None
    if any(not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1
           for v in (scene_score,subject_score)):
        raise ValueError('Both scene and subject scores must be finite in [0,1]')
    return (scene_score+subject_score)/2
