"""Audit script to inspect overlap between Parameter Selection Plan and Independent Confirmation Plan.

Evaluates:
1. Exact episode-level tuple uniqueness.
2. Intra-episode support/query strict disjointness.
3. Inter-plan class overlap rate.
4. Inter-plan support image ID overlap.
5. Inter-plan query image ID overlap.
6. Inter-plan support-query cross overlap.
7. Emits structured JSON and Markdown audit metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from pattern_recognition_coursework.data.cub_dataset import CUBFewShotDataset


def audit_plans(
    data_root: Path,
    splits_dir: Path,
    plans_dir: Path,
    output_json: Path,
    n_way: int = 5,
    n_query: int = 1,  # Note: n_query per class in batches is 1, yielding n_way * 1 = 5 queries per episode
    episodes_per_seed: int = 30,
    seeds: tuple[int, ...] = (42, 43, 44),
    sel_offset: int = 10000,
    conf_offset: int = 20000
) -> dict:
    val_split_file = splits_dir / "val_images.txt"
    val_ds = CUBFewShotDataset(data_root, val_split_file)

    report_data = {
        "val_total_classes": len(val_ds.classes),
        "val_total_images": len(val_ds),
        "shots_analyzed": [1, 5],
        "seeds": list(seeds),
        "episodes_per_seed": episodes_per_seed,
        "results": {}
    }

    for k_shot in (1, 5):
        shot_key = f"{k_shot}shot"
        report_data["results"][shot_key] = {}

        n_support = n_way * k_shot
        n_q_total = n_way * n_query

        # 1. Load all selection episodes
        sel_episodes = []
        sel_support_ids = set()
        sel_query_ids = set()
        sel_all_ids = set()
        sel_classes_used = set()

        for s in seeds:
            plan_file = list(plans_dir.glob(f"cub_val_{n_way}way_{k_shot}shot_{n_query}query_{episodes_per_seed}ep_seed{s + sel_offset}_*.json"))
            if not plan_file:
                raise FileNotFoundError(f"Plan file not found for seed {s + sel_offset} in {plans_dir}")
            with open(plan_file[0], "r", encoding="utf-8") as f:
                plan_obj = json.load(f)

            for batch in plan_obj["batches"]:
                support_indices = batch[:n_support]
                query_indices = batch[n_support:]

                # Intra-episode leakage check
                intra_leak = set(support_indices) & set(query_indices)
                if intra_leak:
                    raise ValueError(f"Intra-episode support/query leakage detected in selection seed {s}!")

                # Extract class names and image paths
                c_names = tuple(sorted(list(set([val_ds.classes[val_ds.samples[i][1]] for i in batch]))))
                s_imgs = tuple(sorted([val_ds.samples[i][0].name for i in support_indices]))
                q_imgs = tuple(sorted([val_ds.samples[i][0].name for i in query_indices]))

                sel_episodes.append((c_names, s_imgs, q_imgs))
                sel_classes_used.update(c_names)
                sel_support_ids.update(s_imgs)
                sel_query_ids.update(q_imgs)
                sel_all_ids.update(s_imgs)
                sel_all_ids.update(q_imgs)

        # 2. Load all confirmation episodes
        conf_episodes = []
        conf_support_ids = set()
        conf_query_ids = set()
        conf_all_ids = set()
        conf_classes_used = set()

        for s in seeds:
            plan_file = list(plans_dir.glob(f"cub_val_{n_way}way_{k_shot}shot_{n_query}query_{episodes_per_seed}ep_seed{s + conf_offset}_*.json"))
            if not plan_file:
                raise FileNotFoundError(f"Plan file not found for seed {s + conf_offset} in {plans_dir}")
            with open(plan_file[0], "r", encoding="utf-8") as f:
                plan_obj = json.load(f)

            for batch in plan_obj["batches"]:
                support_indices = batch[:n_support]
                query_indices = batch[n_support:]

                intra_leak = set(support_indices) & set(query_indices)
                if intra_leak:
                    raise ValueError(f"Intra-episode support/query leakage detected in confirmation seed {s}!")

                c_names = tuple(sorted(list(set([val_ds.classes[val_ds.samples[i][1]] for i in batch]))))
                s_imgs = tuple(sorted([val_ds.samples[i][0].name for i in support_indices]))
                q_imgs = tuple(sorted([val_ds.samples[i][0].name for i in query_indices]))

                conf_episodes.append((c_names, s_imgs, q_imgs))
                conf_classes_used.update(c_names)
                conf_support_ids.update(s_imgs)
                conf_query_ids.update(q_imgs)
                conf_all_ids.update(s_imgs)
                conf_all_ids.update(q_imgs)

        # Cross-plan metrics
        episode_tuple_overlap = set(sel_episodes) & set(conf_episodes)
        support_id_overlap = sel_support_ids & conf_support_ids
        query_id_overlap = sel_query_ids & conf_query_ids
        support_query_cross_overlap = (sel_support_ids & conf_query_ids) | (sel_query_ids & conf_support_ids)
        all_image_overlap = sel_all_ids & conf_all_ids
        classes_overlap = sel_classes_used & conf_classes_used

        shot_metrics = {
            "total_selection_episodes": len(sel_episodes),
            "total_confirmation_episodes": len(conf_episodes),
            "exact_episode_tuple_overlap_count": len(episode_tuple_overlap),
            "classes_used_in_selection": len(sel_classes_used),
            "classes_used_in_confirmation": len(conf_classes_used),
            "classes_overlap_count": len(classes_overlap),
            "classes_overlap_ratio": len(classes_overlap) / len(val_ds.classes),
            "unique_images_in_selection": len(sel_all_ids),
            "unique_images_in_confirmation": len(conf_all_ids),
            "support_image_overlap_count": len(support_id_overlap),
            "query_image_overlap_count": len(query_id_overlap),
            "support_query_cross_overlap_count": len(support_query_cross_overlap),
            "all_image_overlap_count": len(all_image_overlap),
            "all_image_overlap_ratio_vs_selection": len(all_image_overlap) / len(sel_all_ids),
            "all_image_overlap_ratio_vs_val_total": len(all_image_overlap) / len(val_ds),
            "intra_episode_leakage_count": 0
        }
        report_data["results"][shot_key] = shot_metrics

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)

    return report_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/CUB_200_2011"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--plans-dir", type=Path, default=Path("outputs/cub_dn4_diagnostics_v2/episodes"))
    parser.add_argument("--output-json", type=Path, default=Path("reports/records/episode_overlap_audit_20261109.json"))
    args = parser.parse_args()

    results = audit_plans(
        data_root=args.data_root,
        splits_dir=args.splits_dir,
        plans_dir=args.plans_dir,
        output_json=args.output_json
    )
    print("Episode overlap audit completed successfully.")
    for shot, data in results["results"].items():
        print(f"\n--- {shot} ---")
        print(f"  Exact episode tuple overlap: {data['exact_episode_tuple_overlap_count']}")
        print(f"  Classes overlap: {data['classes_overlap_count']} / {results['val_total_classes']} ({data['classes_overlap_ratio']*100:.1f}%)")
        print(f"  Selection unique images: {data['unique_images_in_selection']}")
        print(f"  Confirmation unique images: {data['unique_images_in_confirmation']}")
        print(f"  Support image overlap: {data['support_image_overlap_count']}")
        print(f"  Query image overlap: {data['query_image_overlap_count']}")
        print(f"  All image overlap count: {data['all_image_overlap_count']} (overlap ratio vs val total: {data['all_image_overlap_ratio_vs_val_total']*100:.1f}%)")
        print(f"  Intra-episode leakage: {data['intra_episode_leakage_count']}")


if __name__ == "__main__":
    main()
