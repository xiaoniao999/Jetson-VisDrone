"""Additional intervention evidence must be copied and remain hash-verified."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from modelopt_sensitivity_board_test import fixture
from modelopt_sensitivity_quality import export_engine_loader


class InterventionExportTests(unittest.TestCase):
    def test_exact_export_copy_gets_and_verifies_additional_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'engine';source.mkdir();fixture(source)
            output=root/'export';copied=output/'engine_evidence';shutil.copytree(source,copied)
            (copied/'intervention.json').unlink()
            load=export_engine_loader(source/'engine.json',output)
            load(copied/'engine.json')
            self.assertEqual((source/'intervention.json').read_bytes(),(copied/'intervention.json').read_bytes())

    def test_changed_additional_evidence_cannot_be_replaced_to_hide_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'engine';source.mkdir();fixture(source)
            output=root/'export';copied=output/'engine_evidence';shutil.copytree(source,copied)
            (copied/'intervention.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'evidence changed'):
                export_engine_loader(source/'engine.json',output)(copied/'engine.json')

    def test_unrelated_directory_is_not_silently_repaired(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'engine';source.mkdir();fixture(source)
            unrelated=root/'unrelated';shutil.copytree(source,unrelated);(unrelated/'intervention.json').unlink()
            with self.assertRaises(FileNotFoundError):
                export_engine_loader(source/'engine.json',root/'export')(unrelated/'engine.json')
            self.assertFalse((unrelated/'intervention.json').exists())


if __name__=='__main__':unittest.main(verbosity=2)
