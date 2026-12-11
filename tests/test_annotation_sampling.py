"""Regression checks for sample size, uniqueness, weights and portable CLI output."""
import csv
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/create_annotation_csv.py'
spec = importlib.util.spec_from_file_location('annotation', SCRIPT)
annotation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(annotation)


class AnnotationTests(unittest.TestCase):
    def metadata(self, folder, capacities):
        path = Path(folder) / 'metadata.csv'
        with path.open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.writer(stream)
            writer.writerow(['page_id', 'file_name', 'newspaper_id'])
            for group, size in capacities.items():
                for i in range(size):
                    writer.writerow([f'{group}_page_{i}', f'{group}_{i}.png', group])
        return path

    def test_exact_requested_size(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.metadata(folder, {'1905_Русские': 80, '1900': 80, '1914': 80, 'novv_1917': 80})
            rows, counts = annotation.select_rows(path, 17)
            self.assertEqual(len(rows), 17)
            self.assertEqual(len({r['file_name'] for r in rows}), 17)
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_capacity_shortage_is_redistributed(self):
        self.assertEqual(annotation.allocate_counts({'a': 1, 'b': 20}, 10), {'a': 1, 'b': 9})

    def test_request_larger_than_population(self):
        self.assertEqual(annotation.allocate_counts({'a': 2, 'b': 3}, 50), {'a': 2, 'b': 3})

    def test_relative_weights(self):
        self.assertEqual(annotation.allocate_counts({'a': 100, 'b': 100}, 20, {'a': 3, 'b': 1}), {'a': 15, 'b': 5})

    def test_seed_reproducibility(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.metadata(folder, {'a': 30, 'b': 30})
            first, _ = annotation.select_rows(path, 10, seed=42)
            second, _ = annotation.select_rows(path, 10, seed=42)
            other, _ = annotation.select_rows(path, 10, seed=43)
            self.assertEqual(first, second)
            self.assertNotEqual(first, other)

    def test_duplicate_names_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'metadata.csv'
            path.write_text('page_id,file_name\na_page_1,same.png\nb_page_2,same.png\n')
            with self.assertRaises(ValueError):
                annotation.select_rows(path, 2)

    def test_output_without_parent_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.metadata(folder, {'a': 10})
            result = subprocess.run([sys.executable, str(SCRIPT), '--metadata', str(path),
                                     '--output', 'annotation.csv', '--n_samples', '4'],
                                    cwd=folder, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with (Path(folder) / 'annotation.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)


if __name__ == '__main__':
    unittest.main()
