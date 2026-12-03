


def aggregate(reports):
    """Sample-macro averages; no mixing of unlike metric units or global score."""
    from presentation_bench.common.data import digest
    collected = {}
    for report in reports:
        for name, metric in report["metrics"].items():
            item = collected.setdefault(name, {"values": [], "skipped": 0, "unit": metric["unit"], 'scopes': set(), 'methods': set(),
                                               'units':set(), 'skipped_reasons':{}, 'diagnostics':[]})
            # An unresolved, observed sample still belongs to a protocol. Ignoring
            # it here lets an old numeric score hide newer unknown observations.
            observed = metric.get('n',0) > 0 or metric['details'].get('total_frames',0)>0 or metric['details'].get('requests',0)>0
            if observed or metric['status']=='ok':
                item['units'].add(metric['unit'])
                if len(item['units'])>1:
                    raise ValueError(f'incompatible units for {name}')
                item['unit'] = metric['unit']
                assessment = metric['details'].get('assessment', {'method': 'unspecified'})
                if not isinstance(assessment,dict): assessment={'method':'unspecified'}
                item['methods'].add((assessment['method'], assessment.get('annotator') if assessment['method'] == 'model' else None))
                if len(item['methods']) > 1:
                    raise ValueError(f'cannot aggregate {name} across assessment methods/models')
                if name in ('visual_fact_accuracy', 'speech_fact_accuracy'):
                    item['scopes'].add(tuple(metric['details'].get(k) for k in
                        ('reference_kind','reference_version','verification_protocol','scoring_version','judge')))
                    if len(item['scopes']) > 1:
                        raise ValueError('cannot aggregate fact correctness across review protocols/models')
                if name == 'speech_visual_alignment':
                    item['scopes'].add(metric['details'].get('protocol_version', None))
                    if len(item['scopes']) > 1:
                        raise ValueError('cannot aggregate speech visual alignment across protocols')
                if name == 'avatar_visual_quality':
                    item['scopes'].add(tuple(metric['details'].get(k) for k in
                        ('protocol_version', 'prompt_sha256', 'window_seconds', 'sampling_hz', 'score_scope', 'reference_mode')))
                    if len(item['scopes']) > 1:
                        raise ValueError('cannot aggregate avatar visual quality across protocols/sampling')
                if name == 'lip_sync_quality':
                    item['scopes'].add((metric['details']['protocol_version'], metric['details']['rules_sha256']))
                    if len(item['scopes']) > 1:
                        raise ValueError('cannot aggregate lip sync across scoring rules')
                    signature = metric['details'].get('measurement_signature')
                    if signature:
                        item.setdefault('sync_models', set()).add(signature)
                        if len(item['sync_models']) > 1:
                            raise ValueError('cannot aggregate lip sync across measurement models')
            if metric['status']=='ok':
                item['values'].append(metric['value'])
            else:
                item["skipped"] += 1
                reason=metric.get('reason') or 'unspecified'
                item['skipped_reasons'][reason]=item['skipped_reasons'].get(reason,0)+1
            diagnostics = {k:metric['details'][k] for k in
                ('observed_value','window_coverage','duration_coverage','category_coverage','region_coverage','completion_rate','score_bounds','bounds','dimensions') if k in metric['details']}
            if diagnostics: item['diagnostics'].append({'sample_id':report.get('sample_id'), **diagnostics})
    output = {}
    for name,x in collected.items():
        output[name] = {'macro_mean':sum(x['values'])/len(x['values']) if x['values'] else None,
                        'evaluated_samples':len(x['values']), 'skipped_samples':x['skipped'], 'unit':x['unit'],
                        'skipped_reasons':x['skipped_reasons'], 'diagnostics':x['diagnostics']}
    return output

