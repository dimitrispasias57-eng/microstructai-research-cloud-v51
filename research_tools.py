"""Research-only inspection of frozen diagnostics and user-supplied evidence."""
import csv
import io
import json
import re
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

import backend as b
import extensions as e
import reporting as rpt

CAMERA = 'Camera presets / Diagnostics'
HANDOFF = 'External evidence / Research inputs'
CAL = ['candidateID', 'calibrationScore', 'negativeFalsePositivePenalty',
       'positiveDetectionScore', 'positiveAutoStartFrame', 'userStartFrame']
CASES = ['case_id', 'result', 'review_1', 'review_2']
MECHANICS = ['case_id', 'image_descriptor', 'reference_value', 'reference_unit']
GT = ['analysisIndex_1based', 'GT_nObjects', 'GT_meanArea', 'GT_meanDiam', 'GT_Xi_px',
      'GT_lacunarity16', 'GT_skelDensity', 'Dice_auto_vs_GT', 'IoU_auto_vs_GT']
GROUP = ['case_id', 'groupLabel', 'mean_A', 'mean_B']
SAMPLES = {
    'Reference diagnostics': [GT, [1, 4, 25, 5, 6, 1.2, .4, .8, .68], [2, 5, 23, 4, 6, 1.1, .3, .7, .54]],
    'Sample means': [GROUP, ['S1', 'A', 1, 3], ['S2', 'A', 2, 7], ['S3', 'B', 4, 6], ['S4', 'B', 5, 9]],
    'Camera results': [CAL, [1, .6, .2, .5, 5, 4], [2, .4, .4, .3, 3, 4], [3, .7, .1, .6, 4, 4]],
    'External mask review': [CASES, ['A01', 'MASK', 'GOOD', 'MINOR_ERROR'],
                             ['A02', 'ABSTAIN', '', ''], ['A03', 'MASK', '', '']],
    'Mechanical reference pairs': [MECHANICS, ['A01', .4, 7, 'Pa'], ['A02', .6, 9, 'Pa']]
}


def sample_bytes(label):
    cols, *rows = SAMPLES[label]
    return pd.DataFrame(rows, columns=cols).to_csv(index=False).encode()


def parse_table(raw, label):
    if len(raw) > 1024**2:
        raise ValueError('CSV limit is 1 MiB.')
    reader = csv.reader(io.StringIO(raw.decode('utf-8-sig')), strict=True)
    names = next(reader, [])
    cols = SAMPLES[label][0]
    required = cols[:-1] if cols == CAL else cols
    if not set(required) <= set(names) or len(names) != len(set(names)) or len(names) > 200:
        raise ValueError('Supply unique columns including '+', '.join(required))
    rows = []
    for row in reader:
        if len(row) != len(names) or len(rows) >= 1000:
            raise ValueError('Use 1–1,000 complete CSV rows with matching column counts.')
        rows.append(dict(zip(names, row)))
    if not rows:
        raise ValueError('No rows supplied.')
    df = pd.DataFrame(rows, columns=cols).fillna('')
    if cols == CAL:
        for col in cols:
            df[col] = pd.to_numeric(df[col].replace('', np.nan), errors='raise')
        ids = df.candidateID
        if (np.isinf(df.to_numpy()).any() or ids.isna().any() or not ids.is_unique
                or (ids % 1 != 0).any() or (ids < 1).any() or df.calibrationScore.isna().any()):
            raise ValueError('Use positive unique integer candidate IDs and finite scores.')
        return df
    if cols == GT:
        df = df.apply(pd.to_numeric, errors='raise')
        if not np.isfinite(df.to_numpy()).all() or not df.analysisIndex_1based.is_unique:
            raise ValueError('Use unique observation indices and finite measurements.')
        if not df[GT[-2:]].apply(lambda x: x.between(0, 1)).all().all():
            raise ValueError('Dice and IoU must be between zero and one.')
        return df
    if not df.case_id.str.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}').all() or not df.case_id.is_unique:
        raise ValueError('Use unique de-identified case codes, up to 48 characters.')
    if cols == GROUP:
        if not df.groupLabel.str.fullmatch('[a-zA-Z0-9_-]{1,24}').all() or df.groupLabel.nunique() > 12:
            raise ValueError('Use at most 12 short group codes.')
        for name in GROUP[2:]:
            df[name] = pd.to_numeric(df[name], errors='raise')
            if not np.isfinite(df[name]).all():
                raise ValueError('Provide two finite means per sample.')
        return df
    if cols == CASES:
        grades = ['', 'GOOD', 'MINOR_ERROR', 'MAJOR_ERROR', 'UNCERTAIN']
        reviewed = df[['review_1', 'review_2']].ne('').sum(axis=1)
        if (not df.result.isin(['MASK', 'ABSTAIN']).all()
                or not df[['review_1', 'review_2']].isin(grades).all().all()
                or ((df.result == 'ABSTAIN') & (reviewed > 0)).any()):
            raise ValueError('Use MASK or ABSTAIN. Leave reviews blank for abstentions. Check grade spelling.')
        df['review_count'] = reviewed
        df['agreement'] = np.where(reviewed == 2, np.where(df.review_1 == df.review_2, 'same', 'different'), 'unavailable')
    else:
        for col in MECHANICS[1:3]:
            df[col] = pd.to_numeric(df[col], errors='raise')
            if not np.isfinite(df[col]).all():
                raise ValueError('Each pair needs two finite measurements.')
        if df.reference_unit.nunique() != 1 or not re.fullmatch('[A-Za-zµ][A-Za-zµ0-9/^-]{0,20}', df.reference_unit.iloc[0]):
            raise ValueError('Supply a common reference unit for this table.')
    return df


def table_input(api, label):
    st.download_button('Download synthetic example CSV', sample_bytes(label), 'example.csv', 'text/csv')
    demo = st.checkbox('Use synthetic example for software testing', key='demo_'+label)
    if demo:
        raw = sample_bytes(label)
    else:
        f = api['upload'](label+' CSV', 'table_'+label, False, ['csv'])
        if not f:
            return None, None
        raw = f.getvalue()
    df = parse_table(raw, label)
    st.dataframe(df, hide_index=True)
    st.caption('Only the displayed columns are used. Missing entries remain missing.')
    return df, dict(input_count=len(df), analysed_count=len(df), input_sha256=b.native.sha_bytes(raw),
                    source='synthetic software fixture' if demo else 'user supplied', workflow=label)


def gallery(factory, args, label, figures, extras):
    for fmt in ('png', 'svg', 'pdf'):
        data = rpt.existing_figure_bytes(factory, *args, format=fmt)
        (figures if fmt == 'png' else extras)[label+'.'+fmt] = data
    st.image(figures[label+'.png'], width='stretch')


def debug_bundle(raw, rbc):
    image = b.decode_batch([('input.png', raw)])[0]['image']
    if image.ndim != 2 or image.size > 512**2:
        raise ValueError('Use one original grayscale plane of at most 262,144 pixels.')
    engine = b.rbc_engine()
    fn = engine.build_rbc_mask_debug_bundle if rbc else engine.build_enhanced_object_debug_bundle
    params = b.rbc_defaults() if rbc else {}
    with e.capacity(), b.ENGINE_LOCK:
        bundle, report = fn(image, params.copy(), 'input.png')
    with zipfile.ZipFile(io.BytesIO(bundle)) as z:
        listing = pd.DataFrame([{'file': f.filename, 'bytes': f.file_size} for f in z.infolist()])
    return listing, bundle, b.json_safe(report), params


def camera(api):
    api['header'](CAMERA)
    engine = b.rbc_engine()
    mode = st.radio('Diagnostic workflow', ['Camera results', 'Preset grid plan', 'RBC mask debug', 'Object mask debug',
                                              'Reference diagnostics', 'Sample means'])
    figures, extras = {}, {}
    if mode == 'Preset grid plan':
        from modules.calibration import generate_calibration_candidates
        st.info('Preview the existing candidate list only. No images are evaluated, no scores are estimated and no settings are applied. A candidate may disable the maximum-gap filter.')
        name = st.selectbox('Starting preset', list(engine.DEFAULT_CAMERA_PRESETS))
        count = st.number_input('Planned candidates', 2, 100, 8)
        rows = generate_calibration_candidates(dict(engine.DEFAULT_CAMERA_PRESETS[name]), count)
        df = pd.DataFrame(rows)
        for col in df.select_dtypes(include='object'):
            df[col] = df[col].astype('string')
        df.insert(0, 'candidateID', range(1, len(df)+1))
        st.dataframe(df, hide_index=True)
        meta = dict(workflow=mode, base_preset=name, requested=count, input_count=1,
                    analysed_count=0, evaluated=False, applied=False)
    elif mode in ('Reference diagnostics', 'Sample means'):
        from modules import plotting as plots
        reference = mode == 'Reference diagnostics'
        st.write('Use saved reference descriptors with documented overlap values. Reference independence is not established by plotting.' if reference else
                 'Use one row per sample. Map two consistent sample-level means to mean_A and mean_B. Record the descriptors and units in project notes. Correlation is descriptive only.')
        df, meta = table_input(api, mode)
        if df is None or not st.button('Plot supplied values'):
            return
        with e.capacity():
            if reference:
                gallery(plots.plot_gt_summary, (df,), 'reference_metrics', figures, extras)
                gallery(plots.plot_segmentation_quality, (df,), 'reference_overlap', figures, extras)
            else:
                corr, counts = engine.compute_correlation_matrix(df[GROUP[2:]])
                extras['pair_counts.csv'] = rpt.csv_bytes(counts.reset_index())
                gallery(engine.plot_sample_mean_correlation_matrix, (corr, 'Supplied means'), 'sample_means', figures, extras)
                for col in GROUP[2:]:
                    gallery(plots.plot_group_boxplot, (df, col), 'groups_'+col, figures, extras)
    elif mode == 'Camera results':
        st.write('Inspect saved candidate scores. Use the example column names. The visual start column is optional. No search runs here.')
        df, meta = table_input(api, mode)
        if df is None or not st.button('Render saved calibration plots'):
            return
        with e.capacity():
            for kind in ('scores', 'tradeoff', 'top_starts', 'user_start'):
                gallery(getattr(engine, 'plot_calibration_'+kind), (df,), 'calibration_'+kind, figures, extras)
    else:
        rbc = mode.startswith('RBC')
        st.warning('Isolated debug run. The RBC reference branch forces Iraw01 and disables the maximum-gap filter. The object branch uses enhanced generic defaults. Neither replaces a primary mask or grants review.')
        demo = st.checkbox('Use a synthetic grayscale frame')
        if demo:
            raw = b.fixture_frames(1)[0][1]
        else:
            file = api['upload']('One grayscale PNG', 'debug_frame', False, ['png'])
            if not file:
                return
            raw = file.getvalue()
        if not st.button('Build isolated debug bundle'):
            return
        df, bundle, report, params = debug_bundle(raw, rbc)
        st.dataframe(df, hide_index=True)
        st.json(report, expanded=False)
        extras['isolated_debug.zip'] = bundle
        meta = dict(input_count=1, analysed_count=1, workflow=mode, primary_result=False,
                    input_sha256=b.native.sha_bytes(raw), synthetic=demo, parameters=params, debug_report=report,
                    reference_max_gap_disabled=rbc)
    api['export'](CAMERA, df, meta, figures, extras)


def mechanism(raw):
    schema = e.si.future_mechanism_lab_schema()
    if len(raw) > 256*1024:
        raise ValueError('JSON limit is 256 KiB.')
    def unique(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError('Duplicate JSON keys.')
        return dict(pairs)
    obj = json.loads(raw, object_pairs_hook=unique)
    json.dumps(obj, allow_nan=False)
    if not isinstance(obj, dict) or set(obj) != set(schema['acceptedFutureFields']):
        raise ValueError('Use precisely the fields in the supplied mechanism template.')
    checks = []
    for field, kind in schema['acceptedFutureFields'].items():
        value = obj[field]
        if kind == 'table':
            valid = isinstance(value, list) and all(isinstance(row, dict) and row
                    and set(row) == set(value[0]) for row in value)
        else:
            valid = isinstance(value, dict if kind == 'object' else str)
        if not valid:
            raise ValueError('Wrong structure for '+field)
        checks.append(dict(field=field, expected=kind, populated=bool(value),
                           rows=len(value) if kind == 'table' else None))
    return pd.DataFrame(checks)


def handoff(api):
    api['header'](HANDOFF)
    mode = st.radio('Evidence type', ['External mask review', 'Mechanical reference pairs', 'Mechanism schema'])
    if mode == 'Mechanism schema':
        schema = e.si.future_mechanism_lab_schema()
        st.write('Check a proposed research interchange file. Tables use arrays of records. Empty fields are flagged. No mechanism is assigned.')
        st.json(schema)
        template = {k: {'string':'', 'object':{}, 'table':[]}[t] for k,t in schema['acceptedFutureFields'].items()}
        raw = json.dumps(template, indent=2).encode()
        st.download_button('Download JSON template', raw, 'mechanism_template.json', 'application/json')
        if not st.checkbox('Inspect empty template'):
            file = api['upload']('Proposed research JSON', 'future_schema', False, ['json'])
            if not file:
                return
            raw = file.getvalue()
        df = mechanism(raw)
        st.dataframe(df, hide_index=True)
        meta = dict(input_count=1, analysed_count=1, workflow=mode, input_sha256=b.native.sha_bytes(raw),
                    classificationEnabled=False, scope='Field structure only')
    else:
        if mode == 'External mask review':
            st.write('Audit a de-identified case list from a supervised local run such as Astra-M2. Include every abstention. Use GOOD, MINOR_ERROR, MAJOR_ERROR, UNCERTAIN or blank. No review is applied to an app mask.')
        else:
            st.write('Check one-to-one pairing with independently measured references. Use one descriptor, protocol and reference unit per file. Use Descriptive / Reference-table Comparison for paired analysis. Mechanical values must come from the reference instrument.')
        df, meta = table_input(api, mode)
        if df is None:
            return
        if mode == 'External mask review':
            n = int((df.result == 'MASK').sum())
            agreed = int((df.agreement == 'same').sum())
            paired = int((df.review_count == 2).sum())
            meta.update(masks=n, abstentions=len(df)-n, paired_reviews=paired,
                        agreements=agreed, unreviewed_masks=int(((df.result=='MASK') & (df.review_count==0)).sum()))
            st.write(f'Masks {n}/{len(df)} · abstentions {len(df)-n} · paired reviews {paired} · matching pairs {agreed}')
        else:
            meta.update(mechanical_inference=False, reference_unit=df.reference_unit.iloc[0])
            st.write(f'{len(df)} unique pairs · reference unit {meta["reference_unit"]}')
            st.scatter_chart(df, x='image_descriptor', y='reference_value')
    api['export'](HANDOFF, df, meta)


def object_plots(engine, df, figs, extras):
    from modules import plotting as plots
    mode = st.selectbox('Additional object diagnostics', ['None', 'Object Spearman', 'Average metric profile',
                        'Metric trends', 'Histograms', 'Selected metric correlation'])
    if mode == 'None':
        return
    filt = st.selectbox('Diagnostic frame filter', engine.AVERAGE_FRAME_FILTER_OPTIONS)
    st.caption('Descriptive relationships among frames only. Frames are dependent.')
    if mode == 'Object Spearman':
        _, corr, pairs, reason = engine.build_object_correlation_outputs(df, filt)
        if reason:
            st.warning(reason)
            return
        extras['object_pairs.csv'] = rpt.csv_bytes(pairs)
        factory, args = engine.plot_object_spearman_correlation_matrix, (corr, filt)
    else:
        filtered = engine.filter_average_profile_rows(df, 'object', filt)
        if filtered.empty:
            st.info('No eligible observations.')
            return
        if mode == 'Average metric profile':
            stat = st.selectbox('Profile statistic', engine.AVERAGE_STAT_OPTIONS)
            scale = st.selectbox('Profile scale', engine.AVERAGE_SCALE_OPTIONS)
            specs = engine.resolve_metric_specs(filtered, engine.average_profile_specs('object', filt))
            profile = engine.build_average_metric_profile_df(filtered, specs, 'Object Mode', filt, stat, scale)
            if len(profile) < 2:
                st.info('Two eligible descriptors required.')
                return
            extras['object_profile.csv'] = rpt.csv_bytes(profile)
            factory, args = engine.plot_average_metric_profile, (profile, 'Object profile · '+filt, scale)
        else:
            cols = b.finite_numeric_columns(filtered)
            selected = st.multiselect('Object descriptors', cols, default=cols[:3], max_selections=8)
            if not selected:
                return
            if mode == 'Selected metric correlation':
                if len(selected) < 2:
                    st.info('Choose at least two descriptors.')
                    return
                corr, counts = engine.compute_correlation_matrix(filtered[selected])
                extras['pair_counts.csv'] = rpt.csv_bytes(counts.reset_index())
                factory, args = engine.plot_correlation_matrix, (corr, 'Spearman · '+filt)
            else:
                factory = plots.plot_histograms if mode == 'Histograms' else plots.plot_metric_lines
                args = (filtered, selected)
    extras['object_plot.json'] = json.dumps(dict(display=mode, frame_filter=filt)).encode()
    gallery(factory, args, 'object_detail', figs, extras)
