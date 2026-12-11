"""Select a reproducible, stratified batch of line images for manual transcription.

Only the Python standard library is needed. The script does not perform OCR.
Run with --help for the input/output contract and weighting options.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import random
from collections import defaultdict


def extract_newspaper_key(page_id):
    """Legacy filename heuristic; prefer an explicit newspaper_id in metadata."""
    prefix = page_id.split('_page_', 1)[0]
    parts = prefix.split('_')
    if len(parts) >= 2 and len(parts[0]) == 4 and parts[0].isdigit():
        title = next((p for p in parts[1:] if p and p[0].isupper()), '')
        return f'{parts[0]}_{title}' if title else parts[0]
    if parts[0] == 'novv' and len(parts) > 1 and parts[1].isdigit():
        return f'novv_{parts[1][:4]}'
    return parts[0]


def allocate_counts(capacities, target, weights=None):
    """Largest-remainder allocation, redistributing quotas when groups run out."""
    weights = weights or {}
    counts = dict.fromkeys(capacities, 0)
    remaining = min(target, sum(capacities.values()))
    while remaining:
        active = [g for g in sorted(capacities) if counts[g] < capacities[g]]
        total_weight = sum(weights.get(g, 1.0) for g in active)
        shares = {g: remaining * weights.get(g, 1.0) / total_weight for g in active}
        for g in active:
            take = min(capacities[g] - counts[g], int(shares[g]))
            counts[g] += take
            remaining -= take
        # A partial round uses fractional remainders; capacity deficits are
        # redistributed in the next iteration rather than inflating the result.
        for g in sorted(active, key=lambda g: (-(shares[g] % 1), g)):
            if not remaining:
                break
            if counts[g] < capacities[g]:
                counts[g] += 1
                remaining -= 1
    return counts


def select_rows(metadata, n_samples, seed=42, weights=None):
    groups = defaultdict(list)
    seen = set()
    with Path(metadata).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        if 'file_name' not in fields or not {'page_id', 'newspaper_id'} & fields:
            raise ValueError('Нужны file_name и хотя бы одна колонка page_id / newspaper_id.')
        for row_number, row in enumerate(reader, 2):
            name = (row.get('file_name') or '').strip()
            group = (row.get('newspaper_id') or '').strip()
            page_id = (row.get('page_id') or '').strip()
            if not name or (not group and not page_id):
                raise ValueError(f'Пустой file_name или идентификатор группы: строка {row_number}.')
            if name in seen:
                raise ValueError(f'Повтор file_name: строка {row_number}. Имена должны быть уникальны.')
            seen.add(name)
            group = group or extract_newspaper_key(page_id)
            groups[group].append({'file_name': name, 'group': group})
    if not groups:
        raise ValueError('В CSV нет строк для отбора.')
    unknown = set(weights or {}) - set(groups)
    if unknown:
        raise ValueError('В весах есть неизвестные группы: ' + ', '.join(sorted(unknown)))
    counts = allocate_counts({g: len(v) for g, v in groups.items()}, n_samples, weights)
    rng = random.Random(seed)
    selected = []
    for group in sorted(groups):
        selected.extend(rng.sample(groups[group], counts[group]))
    rng.shuffle(selected)
    return selected, counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, default=Path('data/metadata/lines_metadata.csv'))
    parser.add_argument('--output', type=Path, default=Path('data/metadata/annotation.csv'))
    parser.add_argument('--n_samples', type=int, default=400)
    parser.add_argument('--seed', type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--balanced', action='store_true', help='Равные квоты групп (режим по умолчанию).')
    mode.add_argument('--weights', type=Path, help='JSON: точный group_id → положительный относительный вес.')
    args = parser.parse_args(argv)
    if args.n_samples < 1:
        parser.error('--n_samples должен быть положительным.')
    try:
        weights = None
        if args.weights:
            weights = json.loads(args.weights.read_text(encoding='utf-8-sig'))
            if not isinstance(weights, dict):
                raise ValueError('Файл весов должен содержать JSON-объект.')
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                       and math.isfinite(v) and v > 0 for v in weights.values()):
                raise ValueError('Веса должны быть конечными положительными числами.')
        selected, counts = select_rows(args.metadata, args.n_samples, args.seed, weights)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['file_name', 'text'])
            writer.writerows((row['file_name'], '') for row in selected)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(f'Создан {args.output}: {len(selected)} из запрошенных {args.n_samples} строк.')
    for group in sorted(counts):
        print(f'  {group}: {counts[group]}')
    if len(selected) < args.n_samples:
        print('Доступных строк меньше запроса; выбраны все доступные без повторов.')


if __name__ == '__main__':
    main()
