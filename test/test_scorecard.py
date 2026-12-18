import pytest
import os
import sys
import numpy as np

from metcalcpy.scorecard import Scorecard, pd

cwd = os.path.dirname(__file__)

def test_calculate_scorecard_data(settings):
    scorecard = settings['scorecard']
    scorecard.calculate_scorecard_data()

    result_frame = pd.read_csv(
        scorecard.params['sum_stat_output'], sep='\\s+'
    )

    assert result_frame.size == 72
    assert result_frame.shape == (9, 8)
    assert np.allclose(
    result_frame[(result_frame['model'] == 'DIFF(P200 AFWAOCv3.5.1_d01 120000:240000 HGT BCMSE-P200 NoahMPv3.5.1_d01 120000:240000 HGT BCMSE)')
                 &(result_frame['vx_mask'] == 'EAST')
                 & (result_frame['fcst_lead'] == '120000:240000')]['stat_value'],-6.29828)

    assert np.allclose(
        result_frame[(result_frame[
                          'model'] == 'DIFF_SIG(P200 AFWAOCv3.5.1_d01 360000 HGT BCMSE-P200 NoahMPv3.5.1_d01 360000 HGT BCMSE)')
                     & (result_frame['vx_mask'] == 'NMT')
                     & (result_frame['fcst_lead'] == '120000:240000')]['stat_value'], -0.76703)

    assert np.allclose(
        result_frame[(result_frame[
                          'model'] == 'SINGLE(P200 AFWAOCv3.5.1_d01 480000 HGT BCMSE-P200 NoahMPv3.5.1_d01 480000 HGT BCMSE)')
                     & (result_frame['vx_mask'] == 'EAST')
                     & (result_frame['fcst_lead'] == '480000')]['stat_value'], 439.42705)




@pytest.fixture
def settings():
    """Initialise values for testing.

    Returns:
        dictionary with values of different type
    """
    params = {'append_to_file': False,
              'derived_series_1':
                  [['P200 AFWAOCv3.5.1_d01 120000:240000 HGT BCMSE',
                    'P200 NoahMPv3.5.1_d01 120000:240000 HGT BCMSE',
                    'DIFF'],
                   ['P200 AFWAOCv3.5.1_d01 360000 HGT BCMSE',
                    'P200 NoahMPv3.5.1_d01 360000 HGT BCMSE',
                    'DIFF_SIG'],
                   ['P200 AFWAOCv3.5.1_d01 480000 HGT BCMSE',
                    'P200 NoahMPv3.5.1_d01 480000 HGT BCMSE',
                    'SINGLE']
                   ],
              'equalize_by_indep': True,
              'event_equal': False,
              'fcst_var_val_1': {
                  'HGT':
                      ['BCMSE']},
              'fix_val_list_eq': [],
              'fixed_vars_vals_input': {},
              'indy_plot_val': [],
              'indy_vals': ['EAST',
                            'NMT',
                            'WEST',
                            'G2/TRO'],
              'indy_var': 'vx_mask',
              'line_type': 'sl1l2',
              'list_stat_1':
                  ['BCMSE'],
              'ndays': 10,
              'series_val_1': {
                  'fcst_lead': [
                      '120000:240000',
                      '360000',
                      '480000'],
                  'fcst_lev':
                      ['P200'],
                  'model':
                      ['AFWAOCv3.5.1_d01',
                       'NoahMPv3.5.1_d01']},
              'stat_flag': 'NCAR',
              'sum_stat_input': f'{cwd}/data/scorecard.data',
              'sum_stat_output': f'{cwd}/data/scorecard_output.data',
              'log_dir': f'{cwd}/logs/',
              'log_filename': 'log_scorecard.txt',
              'log_level': 'WARNING'
              }
    scorecard = Scorecard(params)
    settings_dict = dict()
    settings_dict['scorecard'] = scorecard
    return settings_dict

@pytest.mark.parametrize('stat_flag', ['NCAR', 'EMC'])
def test_diff_sig_with_one_case_is_na(settings, tmp_path, stat_flag):
    """DIFF_SIG needs at least two cases; with one case per model the value
    is set to NA instead of raising an error."""
    scorecard = settings['scorecard']

    # keep only the earliest case for every model/lead/region
    input_df = pd.read_csv(scorecard.params['sum_stat_input'], sep='\t')
    one_case_df = (input_df.sort_values('fcst_valid_beg')
                   .groupby(['model', 'fcst_lead', 'vx_mask']).head(1))
    one_case_file = tmp_path / 'scorecard_one_case.data'
    one_case_df.to_csv(one_case_file, sep='\t', index=False, na_rep='NA')

    # the input data is read when the Scorecard is created
    params = dict(scorecard.params)
    params['sum_stat_input'] = str(one_case_file)
    params['sum_stat_output'] = str(tmp_path / 'scorecard_one_case_output.data')
    params['stat_flag'] = stat_flag
    scorecard = Scorecard(params)
    scorecard.calculate_scorecard_data()

    result_frame = pd.read_csv(scorecard.params['sum_stat_output'], sep='\t')
    diff_sig = result_frame[result_frame['model'].str.startswith('DIFF_SIG(')]
    assert not diff_sig.empty
    assert diff_sig['stat_value'].isna().all()


@pytest.mark.parametrize('stat_flag', ['NCAR', 'EMC'])
def test_diff_sig_with_identical_series_is_not_significant(settings, tmp_path, stat_flag):
    """If both models have exactly the same values, DIFF_SIG is 0 (no
    significant difference) instead of NA or an error."""
    scorecard = settings['scorecard']
    model_1, model_2 = scorecard.params['series_val_1']['model']

    # replace the second model's data with a copy of the first model's data
    input_df = pd.read_csv(scorecard.params['sum_stat_input'], sep='\t')
    model_1_df = input_df[input_df['model'] == model_1]
    identical_df = pd.concat([model_1_df, model_1_df.assign(model=model_2)])
    identical_file = tmp_path / 'scorecard_identical.data'
    identical_df.to_csv(identical_file, sep='\t', index=False, na_rep='NA')

    params = dict(scorecard.params)
    params['sum_stat_input'] = str(identical_file)
    params['sum_stat_output'] = str(tmp_path / 'scorecard_identical_output.data')
    params['stat_flag'] = stat_flag
    scorecard = Scorecard(params)
    scorecard.calculate_scorecard_data()

    result_frame = pd.read_csv(scorecard.params['sum_stat_output'], sep='\t')
    diff_sig = result_frame[result_frame['model'].str.startswith('DIFF_SIG(')]
    assert not diff_sig.empty
    assert np.allclose(diff_sig['stat_value'], 0)
