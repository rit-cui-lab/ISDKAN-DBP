import pandas as pd
import numpy as np
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--positive-input", type=Path, required=True)
parser.add_argument("--negative-input", type=Path, required=True)
parser.add_argument("--positive-output", type=Path, required=True)
parser.add_argument("--negative-output", type=Path, required=True)
args = parser.parse_args()

positive_df = pd.read_csv(args.positive_input)
negative_df = pd.read_csv(args.negative_input)

MAX_LENGTH_DIFFERENCE = 20

positive = positive_df.copy()
negative = negative_df.copy()

# Clean the sequences
positive["sequence"] = (positive["sequence"].astype(str).str.replace(r"\s+", "", regex=True).str.upper())
negative["sequence"] = (negative["sequence"].astype(str).str.replace(r"\s+", "", regex=True).str.upper())

# Get sequence lengths
positive["length"] = positive["sequence"].str.len()
negative["length"] = negative["sequence"].str.len()

print(f"Input positive proteins: {len(positive):,}")
print(f"Input negative proteins: {len(negative):,}")

if len(negative) < len(positive):
    raise ValueError("There are fewer negative proteins than positive proteins. ")

# Sort by length
positive = positive.sort_values("length").reset_index(drop=True)
negative = negative.sort_values("length").reset_index(drop=True)

positive_lengths = positive["length"].to_numpy()
negative_lengths = negative["length"].to_numpy()

n_positive = len(positive)
n_negative = len(negative)


# Build candidate matches
candidate_edges = []

if MAX_LENGTH_DIFFERENCE is not None:
    for i, length in enumerate(positive_lengths):
        lower = length - MAX_LENGTH_DIFFERENCE
        upper = length + MAX_LENGTH_DIFFERENCE
        left = np.searchsorted(negative_lengths, lower, side="left")
        right = np.searchsorted(negative_lengths, upper, side="right")
        for j in range(left, right):
            candidate_edges.append((i, j, abs(length - negative_lengths[j])))
else:
    # If no maximum difference is imposed, use the nearest negatives on either side as candidates
    for i, length in enumerate(positive_lengths):
        position = np.searchsorted(negative_lengths, length)
        # Candidate window around the insertion point
        start = max(0, position - 10)
        end = min(n_negative, position + 10)
        for j in range(start, end):
            candidate_edges.append((i, j, abs(length - negative_lengths[j])))


# Check whether all positives have a candidate

candidate_counts = np.zeros(n_positive, dtype=int)

for i, j, cost in candidate_edges:
    candidate_counts[i] += 1

num_without_candidates = np.sum(candidate_counts == 0)

if num_without_candidates > 0:
    print(f"{num_without_candidates} positive proteins have no negative within {MAX_LENGTH_DIFFERENCE} residues")
    # Identify the unmatched positive proteins
    unmatched_positive = positive.loc[candidate_counts == 0, ["prot_id", "sequence", "length"]].copy()
    print("Unmatched positive proteins:")
    print(unmatched_positive[["prot_id", "length"]].to_string(index=False))

    # Find the closest negative protein for each unmatched positive protein
    closest_negative_info = []

    for _, row in unmatched_positive.iterrows():
        pos_length = row["length"]
        # Find the negative protein with the smallest absolute length difference
        closest_idx = np.argmin(np.abs(negative_lengths - pos_length))
        closest_length = negative_lengths[closest_idx]
        closest_difference = abs(pos_length - closest_length)
        closest_negative_info.append({
            "prot_id": row["prot_id"],
            "positive_length": pos_length,
            "closest_negative_length": closest_length,
            "minimum_difference": closest_difference
        })

    raise ValueError(f"{num_without_candidates} positives have no negative within {MAX_LENGTH_DIFFERENCE} residues."
        f"Increase MAX_LENGTH_DIFFERENCE or set it to None."
    )

# Greedily assign the closest matches
candidate_edges.sort(key=lambda x: x[2])

matched_positive_indices = set()
matched_negative_indices = set()

final_matches = []

for positive_idx, negative_idx, difference in candidate_edges:

    if positive_idx in matched_positive_indices:
        continue

    if negative_idx in matched_negative_indices:
        continue

    matched_positive_indices.add(positive_idx)
    matched_negative_indices.add(negative_idx)
    final_matches.append((positive_idx, negative_idx, difference))
    if len(final_matches) == n_positive:
        break

unmatched_positive_indices = [i for i in range(n_positive) if i not in matched_positive_indices]
unmatched_positive = positive.loc[unmatched_positive_indices,["prot_id", "length"]].copy()

# Verify that every positive was matched
if len(final_matches) != n_positive:
    print(f"Only {len(final_matches)} of {n_positive} positives could be matched")

unmatched_output = args.positive_output.parent / "unmatched_positives.csv"
unmatched_output.parent.mkdir(parents=True, exist_ok=True)
unmatched_positive.to_csv(unmatched_output, index=False)
print(f"Unmatched positives saved to: {unmatched_output}")

matches = pd.DataFrame(final_matches, columns=["positive_index", "negative_index", "length_difference"])

# Create final datasets
matched_positive = positive.loc[matches["positive_index"]].copy()
matched_negative = negative.loc[matches["negative_index"]].copy()

# Reset indices
matched_positive = matched_positive.reset_index(drop=True)
matched_negative = matched_negative.reset_index(drop=True)

# Use the final two columns and save to CSV
matched_positive_df = matched_positive[["prot_id", "sequence"]].copy()
matched_negative_df = matched_negative[["prot_id", "sequence"]].copy()

args.positive_output.parent.mkdir(parents=True, exist_ok=True)
args.negative_output.parent.mkdir(parents=True, exist_ok=True)

matched_positive_df.to_csv(args.positive_output, index=False)
matched_negative_df.to_csv(args.negative_output, index=False)

print(f"Matched positives saved to: {args.positive_output}")
print(f"Matched negatives saved to: {args.negative_output}")
