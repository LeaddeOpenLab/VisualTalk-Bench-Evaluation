"""Content identities for the model assets actually used by enabled stages."""
from presentation_bench.common.media import sha256
from presentation_bench.common.qwen_asr import alignment_identity


def model_assets(settings, stages):
    identities = {}
    if 'jerk' in stages:
        identities['pose'] = {'model_sha256':sha256(settings['pose']['model_path'])}
    if set(stages) & {'media','shared_content','pointing'}:
        identities['alignment'] = alignment_identity(settings.get('asr_model_path'))
    return identities
