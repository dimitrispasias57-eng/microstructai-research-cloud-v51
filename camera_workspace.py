"""Bounded camera calibration through the preserved RBC engine. No shared preset changes."""
import json
import math
import time
from types import FunctionType

import backend as b
import extensions as ext
import reporting as rpt
import numpy as np
import pandas as pd
import streamlit as st

NAME = 'Camera calibration'
LIMIT = ('Setup-specific RBC research presets only. An exploratory score is not independent validation. '
         'Candidates may disable maximum-gap filtering. No setting is applied automatically.')
DEMO = 'Synthetic software check'
CONTROL = 'Positive and negative controls'
POSITIVE = 'Positive only'


def fixtures():
    positive = b.fixture_frames(5)
    negative = [(f'control_{i}.png', b.native.png_bytes(np.full((128, 160), 45+i, dtype=np.uint8)))
                for i in range(4)]
    return positive, negative


def presets(engine):
    # The recording interface only accepts scalar presets. Complex profiles remain separate.
    return [k for k, v in engine.DEFAULT_CAMERA_PRESETS.items()
            if all(isinstance(value, (str, int, float, bool)) for value in v.values())]


def prepare(positive, negative, config):
    both = positive + negative
    trials = config['trials']
    fps = config['fps']
    if not 2 <= trials <= 12 or not math.isfinite(fps) or not .001 <= fps <= 10000:
        raise ValueError('Choose 2–12 candidates and a documented positive frame rate within the displayed bounds.')
    if len(positive) < 2 or (config['mode'] != POSITIVE and len(negative) < 2):
        raise ValueError('Select at least two frames for each requested sequence.')
    if config['mode'] == POSITIVE and negative:
        raise ValueError('Select the two-control workflow to use a negative sequence.')
    if config['start'] is not None and not 1 <= config['start'] <= len(positive):
        raise ValueError('Visual start must be inside the positive sequence.')
    if len(both) > 40 or sum(len(raw) for _, raw in both) > 32*1024**2:
        raise ValueError('Calibration accepts at most 40 frames and 32 MiB combined. Use a smaller complete control recording.')
    if trials * len(both) > 120:
        raise ValueError('This search exceeds 120 frame evaluations. Reduce the candidate count.')
    groups = [b.decode_batch(positive), b.decode_batch(negative) if negative else []]
    frames = groups[0] + groups[1]
    if len({(f['image'].shape, str(f['image'].dtype)) for f in frames}) != 1:
        raise ValueError('Both controls must use the same dimensions, channels and bit depth.')
    if {r['sha256'] for r in groups[0]} & {r['sha256'] for r in groups[1]}:
        raise ValueError('The controls share identical image files. Supply independent control sequences.')
    if sum(f['image'].size for f in frames)*trials > 12_000_000:
        raise ValueError('The search exceeds 12 million channel-pixels across trials. Reduce the candidate count or use local analysis.')
    if config['base'] not in presets(b.rbc_engine()):
        raise ValueError('Choose a supported acquisition preset.')
    return groups


def run(groups, config):
    engine = b.rbc_engine()
    name = config['base']
    synthetic = config['mode'] == DEMO or config.get('synthetic', False)
    args = dict(calibrationInputMethod='Upload image files', basePresetName=name,
                maxCalibrationTrials=config['trials'], userStartFrame=config['start'],
                presetName='Synthetic test only' if synthetic else config['name'],
                calibrationMode=config['mode'], negativeControlType=config['control'],
                cameraSetupNotes=f"Base preset {name}. Recorded rate {config['fps']} frames/s.",
                presetUserNotes='Software fixture only' if synthetic else 'Review overlays before any research use.')
    sources = {}
    for kind, group in zip(('positive', 'negative'), groups):
        sources[kind] = [dict(name=f['name'], sha256=f['sha256']) for f in group]
        args[kind+'Uploads'] = [b.Upload(f['name'], f['payload']) for f in group]

    # The original entry point reads FPS only from its selected preset. Bind its exact
    # code to a private preset map for this invocation. Never edit the cached engine.
    fn = engine.run_camera_calibration
    local_presets = dict(engine.DEFAULT_CAMERA_PRESETS)
    local_presets[name] = dict(local_presets[name], matlab_fps=config['fps'])
    scoped = FunctionType(fn.__code__, dict(fn.__globals__, DEFAULT_CAMERA_PRESETS=local_presets),
                          fn.__name__, fn.__defaults__, fn.__closure__)
    t = time.monotonic()
    with ext.capacity(), b.ENGINE_LOCK:
        res = scoped(args)
    elapsed = time.monotonic() - t
    df = res['calibrationResults'].copy()
    if len(df) != config['trials'] or set(df.candidateID) != set(range(1, config['trials']+1)):
        raise ValueError('Incomplete candidate grid. No recommendation exported. '+ ' '.join(res['warnings'][:2]))
    if not np.isfinite(df.calibrationScore).all():
        raise ValueError('A score is unavailable. No recommendation exported.')
    if 'maxGapAreaFilterOption' in df:
        df['maxGapAreaFilterOption'] = df['maxGapAreaFilterOption'].astype('string')
    settings = res['recommendedSettings']
    winner = int(res['bestRow']['candidateID'])
    warnings = list(res['warnings'])
    control_info, panels, extras = {}, {}, {}
    for kind, group in zip(('positive', 'negative'), groups):
        if not group:
            continue
        analysis = res[kind+'Analysis']
        metrics, previews = analysis['metrics'], analysis['previews']
        names = [f['name'] for f in group]
        if (metrics.filename.tolist() != names or [p['filename'] for p in previews] != names
                or analysis['params'].get('matlab_fps') != config['fps']):
            raise ValueError('The winning analysis did not preserve frame order, completeness or recorded rate.')
        if any(analysis['params'].get(k) != settings[k] for k in ('kHi','kLo','sigmaIll','minAreaPx','closeRadius')):
            raise ValueError('Winning settings and stored analysis disagree. No recommendation exported.')
        warnings.extend(str(w) for w in analysis.get('warnings', []))
        extras[kind+'_metrics.csv'] = rpt.csv_bytes(metrics)
        control_info[kind] = dict(count=len(names), params=b.json_safe(analysis['params']))
        for i, p in enumerate(previews):
            image = p.get('camera_crop_gray', p['image'])
            panel = b.native.png_bytes(rpt.panel(image, np.asarray(p['mask'], dtype=bool)))
            panels[f'{kind}_{i+1:03d}.png'] = panel
    flag = bool(res['negativeFalsePositiveDetected'])
    confidence = res['calibrationConfidence']
    preset = json.loads(res['recommendedPresetJson'])
    preset.update(calibrationSource=b.VERSION, syntheticFixture=synthetic, basePreset=name,
                  negativeFalsePositiveDetected=flag, winningCandidate=winner)
    meta = dict(workflow=NAME, configuration=config, input_count=config['trials'], analysed_count=len(df),
                sources=sources, controls=control_info, synthetic=synthetic, applied=False,
                winning_candidate=winner, confidence=confidence, negative_control_used=bool(groups[1]),
                negative_false_positive=flag, recommended_settings=settings, elapsed_seconds=elapsed,
                warnings=warnings, human_review_status='Calibration only. No human mask approvals.')
    report = engine.calibration_report_markdown({**res, 'positiveSource': f'{len(groups[0])} uploaded frames',
                                                 'negativeSource': f'{len(groups[1])} uploaded frames' if groups[1] else 'not provided',
                                                 'recommendedPresetName': 'Research preset'})
    if synthetic:
        report = '**Synthetic software check only. Do not use for camera settings.**\n\n' + report
    extras['calibration_report.md'] = report.encode()
    if not flag:
        extras['camera_preset.json'] = json.dumps(preset, indent=2, allow_nan=False).encode()
    return df, meta, panels, extras


def build_export(groups, config):
    df, meta, panels, extras = run(groups, config)
    engine = b.rbc_engine()
    figures = {}
    for kind in ('scores', 'tradeoff', 'top_starts', 'user_start'):
        if kind == 'user_start' and config['start'] is None:
            continue
        figures['calibration_'+kind+'.png'] = rpt.existing_figure_bytes(
            getattr(engine, 'plot_calibration_'+kind), df)
    figures.update(panels)
    meta['input_shape'] = list(groups[0][0]['image'].shape)
    meta['input_dtype'] = str(groups[0][0]['image'].dtype)
    return df, meta, figures, extras


def page(api):
    api['header'](NAME)
    st.write('Compare camera settings on a complete positive recording. A separate negative recording helps identify false positives. Use one optical setup and a common frame rate.')
    st.caption('2–40 images combined · 32 MiB total · 120 frame evaluations · 12 million channel-pixels across trials. No resizing or frame sampling.')
    mode = st.radio('Calibration inputs', [CONTROL, POSITIVE, DEMO], key='cal_mode')
    pos, neg = [], []
    synthetic = mode == DEMO
    control = 'not provided'
    if synthetic:
        pos, neg = fixtures()
        fps, name, control = 1., 'Synthetic test only', 'Synthetic intensity planes'
        st.info('Software test only. Five generated frames and four flat controls at one synthetic frame per second. These cannot calibrate a real camera.')
    else:
        def images(title, key):
            return [(f.name, f.getvalue()) for f in (api['upload'](title, key) or [])]
        pos = images('Positive recording images', 'cal_positive')
        if mode == CONTROL:
            neg = images('Negative recording images', 'cal_negative')
            control = st.selectbox('Negative control type', ['Blank field', 'No aggregation control', 'Other matched control'])
        else:
            st.warning('Without a negative recording, control false positives cannot be evaluated.')
        synthetic = st.checkbox('These uploads are synthetic software controls', key='cal_synthetic')
        name = st.text_input('Setup label without identifiers', value='Research camera', max_chars=64)
        fps = st.number_input('Recorded frames per second for both sequences', min_value=.001,
                              max_value=10000., value=None, format='%.6f', key='cal_fps')
    engine = b.rbc_engine()
    base = st.selectbox('Base camera preset', presets(engine), key='cal_base')
    trials = st.number_input('Candidates to evaluate', 2, 12, 2, key='cal_count')
    st.caption('The first candidate is the base preset. The remaining candidates use the original reproducible grid. Only scalar camera presets can be imported in the recording workspace.')
    start = st.number_input('Optional visual start in positive recording (first frame is 1)',
                            min_value=1, max_value=40, value=None, key='cal_start')
    cfg = dict(mode=mode, name=name.strip(), fps=fps, control=control, base=base, trials=trials,
               start=start, synthetic=synthetic)
    token = api['signature']([cfg, [[(n, b.native.sha_bytes(raw)) for n,raw in files] for files in (pos,neg)]])
    last = st.session_state.get('camera_search')
    if last and last[0] != token:
        st.session_state.pop('camera_search', None)
        st.info('Inputs changed. The previous recommendation and exports were cleared.')
        last = None
    if not pos or (mode == CONTROL and not neg) or fps is None or not cfg['name']:
        st.info('Provide each selected recording, a setup label and a documented frame rate to continue.')
        return
    groups = prepare(pos, neg, cfg)
    for label, group in zip(('Positive','Negative'), groups):
        if group:
            with st.expander(f'{label} · {len(group)} frames in analysis order'):
                st.text('\n'.join(f"{i+1}. {f['name']}" for i, f in enumerate(group)))
                st.image(b.display_u8(group[0]['image']), caption='First input', width='content')
    confirmed = mode == DEMO or st.checkbox(
        'I verified complete recordings, natural filename order, matched setup and uniform timing.',
        key='cal_ok_'+token)
    if not confirmed:
        st.session_state.pop('camera_search', None)
        last = None
    if st.button('Run camera calibration', disabled=not confirmed, type='primary'):
        st.session_state.pop('camera_search', None)
        with st.spinner('Evaluating the original candidate grid and checking coverage…'):
            result = build_export(groups, cfg)
        last = (token, result)
        st.session_state.camera_search = last
    if not last:
        return
    df, meta, figures, extras = last[1]
    if synthetic:
        st.warning('Synthetic result for software testing only. Do not apply to a real recording.')
    st.subheader(f"Candidate {meta['winning_candidate']} · {meta['confidence']} confidence")
    if meta['confidence'] != 'high':
        st.warning('Limited confidence. Check all overlays and repeat with suitable independent controls before using this setup.')
    if meta['negative_false_positive']:
        st.error('The negative control produced a false positive. Preset download is blocked.')
    elif meta['negative_control_used']:
        st.caption('The historical negative-control false-positive flag was not triggered.')
    if not meta['recommended_settings']['enableMaxGapAreaFilter']:
        st.warning('The highest-scoring preset disables maximum-gap filtering. Check for large-gap artifacts.')
    st.caption(f"{len(df)} candidates evaluated in {meta['elapsed_seconds']:.1f} seconds. No preset has been applied.")
    st.dataframe(df, hide_index=True)
    with st.expander('Winning settings, quality flags and warnings'):
        st.json(b.json_safe(meta['recommended_settings']))
        for warning in meta['warnings']:
            st.text(str(warning))
    for label, data in figures.items():
        if label.startswith('calibration_'):
            st.image(data, width='stretch')
    st.subheader('Control overlays')
    st.caption('Grayscale crop · proposed mask · overlay · contour. Review these before using any settings.')
    for kind, group in zip(('positive','negative'), groups):
        if group:
            i = st.selectbox(kind.title()+' frame', range(len(group)),
                             format_func=lambda i, seq=group: seq[i]['name'], key=kind+'_'+token)
            st.image(figures[f'{kind}_{i+1:03d}.png'], width='stretch')
    if 'camera_preset.json' in extras:
        st.download_button('Download camera preset JSON', extras['camera_preset.json'],
                           'synthetic_camera_preset.json' if synthetic else 'camera_preset.json',
                           'application/json', key='cal_json_'+token, on_click='ignore')
        st.caption('For a real setup, go to RBC Aggregation / Spatial Structure, load the recording and open Existing acquisition preset import / export. Verify the settings before opting in.')
    st.caption('The ZIP includes control measurements, all overlays, ranked scores and setup provenance. The main table counts candidates.')
    meta['status'] = ('SYNTHETIC SOFTWARE TEST' if synthetic else 'SETUP-SPECIFIC RESEARCH CALIBRATION') + ' · '+meta['confidence']+' confidence'
    if meta['negative_false_positive']:
        meta['status'] += ' · FALSE POSITIVE ON CONTROL. DO NOT USE.'
    api['export'](NAME, df, meta, figures, extras)
