"""Mark only benchmark integration checks whose external fixtures are absent."""
from pathlib import Path
import pytest
import importlib.util
def pytest_collection_modifyitems(items):
 root=Path(__file__).resolve().parents[1]
 for item in items:
  if item.originalname=='test_casp_truth_dssp_tables_normalize_cleanly':
   dataset=item.callspec.params['dataset']
   if not list((root/'benchmarks'/dataset/'outputs/phase3/dssp_pdb').glob('*.tsv')):
    item.add_marker(pytest.mark.skip(reason='External benchmark DSSP fixtures are not bundled; see data_index'))
  if item.originalname=='test_feature_audit_records_af2_shapes' and importlib.util.find_spec('colabfold') is None:
   item.add_marker(pytest.mark.skip(reason='AF2 feature construction requires the separate ColabFold model environment'))
