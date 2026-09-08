import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO_DIR = Path('/kaggle/working/CSE425_Project')

GRAPH_CACHE_PATH = (
    REPO_DIR / 'data/task3/processed/task3_graph_cache.npz'
)

DATASET_PATH = (
    REPO_DIR / 'data/task3/task3_dataset.csv'
)

LABEL_CONFIG_PATH = (
    REPO_DIR / 'data/task3/task3_label_config.json'
)

OUTPUT_DIR = (
    REPO_DIR / 'data/task3/graph_samples'
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def choose_indices(indices, y, count):
    indices = np.asarray(indices, dtype=int)

    # Prefer examples containing at least one positive target label.
    positive = indices[
        y[indices].sum(axis=1) > 0
    ]

    pool = positive if len(positive) >= count else indices

    positions = np.linspace(
        0,
        len(pool) - 1,
        count,
        dtype=int
    )

    return pool[positions]


def build_edges(adjacency):
    edges = []
    n = adjacency.shape[0]

    for i in range(n):
        for j in range(i + 1, n):

            if not (adjacency[i, j] or adjacency[j, i]):
                continue

            edge_type = (
                'temporal'
                if abs(i - j) == 1
                else 'similarity'
            )

            edges.append({
                'source': int(i),
                'target': int(j),
                'type': edge_type
            })

    return edges


def main():

    graph_cache = np.load(
        GRAPH_CACHE_PATH
    )

    dataset = pd.read_csv(
        DATASET_PATH,
        dtype={'clip_id': str}
    )

    with open(
        LABEL_CONFIG_PATH,
        'r',
        encoding='utf-8'
    ) as f:
        label_config = json.load(f)

    target_tags = label_config['target_tags']

    x = graph_cache['x']
    adjacency = graph_cache['adjacency']
    y = graph_cache['y']

    train_idx = graph_cache['train_idx']
    val_idx = graph_cache['val_idx']
    test_idx = graph_cache['test_idx']

    # 20 examples total.
    # 10 train + 5 validation + 5 test.
    selections = []

    for split_name, indices, count in [
        ('train', train_idx, 10),
        ('val', val_idx, 5),
        ('test', test_idx, 5),
    ]:

        chosen = choose_indices(
            indices,
            y,
            count
        )

        for idx in chosen:
            selections.append(
                (split_name, int(idx))
            )

    manifest_rows = []

    for sample_number, (split_name, dataset_index) in enumerate(
        selections,
        start=1
    ):

        row = dataset.iloc[dataset_index]

        node_features = x[dataset_index].astype(float)
        adj = adjacency[dataset_index]
        target_vector = y[dataset_index].astype(int)

        positive_labels = [
            target_tags[i]
            for i, value in enumerate(target_vector)
            if value == 1
        ]

        nodes = []

        for node_id in range(node_features.shape[0]):
            nodes.append({
                'node_id': int(node_id),
                'segment_start_sec': int(node_id * 5),
                'segment_end_sec': int((node_id + 1) * 5),
                'feature_dimension': int(node_features.shape[1]),
                'normalized_features': [
                    round(float(v), 6)
                    for v in node_features[node_id]
                ]
            })

        graph_object = {
            'sample_number': sample_number,
            'dataset': 'MagnaTagATune',
            'dataset_index': dataset_index,
            'split': split_name,
            'clip_id': str(row['clip_id']),
            'mp3_path': str(row['mp3_path']),
            'semantic_text': str(row['text']),
            'num_nodes': int(node_features.shape[0]),
            'node_feature_dimension': int(node_features.shape[1]),
            'node_feature_definition': '20 MFCC + 12 chroma',
            'nodes': nodes,
            'edges': build_edges(adj),
            'target_vector': target_vector.tolist(),
            'positive_target_labels': positive_labels
        }

        output_path = (
            OUTPUT_DIR
            / f'graph_{sample_number:02d}.json'
        )

        with open(
            output_path,
            'w',
            encoding='utf-8'
        ) as f:
            json.dump(
                graph_object,
                f,
                indent=2,
                ensure_ascii=False
            )

        manifest_rows.append({
            'graph_file': output_path.name,
            'split': split_name,
            'dataset_index': dataset_index,
            'clip_id': str(row['clip_id']),
            'num_nodes': int(node_features.shape[0]),
            'num_edges': len(graph_object['edges']),
            'positive_labels': '; '.join(positive_labels)
        })

    manifest = pd.DataFrame(
        manifest_rows
    )

    manifest.to_csv(
        OUTPUT_DIR / 'manifest.csv',
        index=False
    )

    print('=' * 65)
    print('TASK 3 GRAPH SAMPLE EXPORT COMPLETE')
    print('=' * 65)
    print('Output directory:', OUTPUT_DIR)
    print('JSON graph files:', len(selections))
    print()
    print(manifest.to_string(index=False))


if __name__ == '__main__':
    main()