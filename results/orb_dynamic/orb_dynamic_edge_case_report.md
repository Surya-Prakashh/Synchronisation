# ORB Dynamic edge-case results

The score is **matched Camera A timeline coverage (%)**. It estimates what percentage of Camera A duration has an ORB-aligned Camera B match. This measures coverage, not visual quality or exact frame-by-frame accuracy.

Calculation: sum the Camera A duration covered by accepted ORB alignment segments, cap the total at Camera A duration, divide by Camera A duration, and multiply by 100. Camera A is 15.2035 seconds in this run. Cases without accepted ORB alignment are scored 0%.

| Edge case name | Algorithm | What is the case | Score of the result | How we calculated the score |
|---|---|---|---:|---|
| fixed_timing_offset | ORB Dynamic | Camera B starts later than the reference timeline. | 96.7% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| random_start_time_difference | ORB Dynamic | Camera B has a randomly selected start-time trim. | 98.9% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| clock_drift | ORB Dynamic | Camera B frame selection gradually runs at a different clock rate. | 99.6% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| frame_rate_variation | ORB Dynamic | Unstable cadence represented by periodic frame skips and repeats. | 95.7% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| dropped_frames | ORB Dynamic | Selected Camera B frames are removed. | 99.6% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| duplicated_frames | ORB Dynamic | Selected Camera B frames are duplicated. | 99.6% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| out_of_order_frames | ORB Dynamic | Neighboring frame pairs are swapped. | 99.6% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| missing_timestamp | ORB Dynamic | A frame/time sample is absent, creating a temporal gap symptom. | 99.6% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| timestamp_reset | ORB Dynamic | Represents a recorder timestamp reset at the midpoint; pixels are retained. | 99.6% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| inconsistent_timestamps | ORB Dynamic | Irregular sample intervals simulate inconsistent timestamp progression. | 99.6% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| different_recording_boundaries | ORB Dynamic | Camera B begins later and ends earlier than Camera A. | 82.9% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| random_file_cut | ORB Dynamic | Camera B file contains a randomly selected contiguous portion. | 87.2% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| different_segment_lengths | ORB Dynamic | Camera B is represented as unequal recording segments joined together. | 99.6% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| missing_segment | ORB Dynamic | A continuous middle interval is absent from Camera B. | 90.2% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| overlapping_segments | ORB Dynamic | A section of footage is repeated to simulate overlapping files. | 99.1% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| recording_interruption | ORB Dynamic | Camera B stops recording temporarily and resumes after missing footage. | 91.3% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| unequal_clip_length | ORB Dynamic | Camera B recording is shorter than the reference recording. | 64.6% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| resolution_difference | ORB Dynamic | Camera B is encoded at half the source width and height. | 99.6% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| image_degradation | ORB Dynamic | Camera B has blur, reduced contrast, and image noise. | 99.6% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| black_and_frozen_frames | ORB Dynamic | Camera B contains a black interval and a frozen-frame interval. | 92.6% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| corrupt_incomplete_recording | ORB Dynamic | Playable file with a visibly corrupted interval and early recording cut. | 80.5% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |
| long_duration_test | ORB Dynamic | Extended Camera B recording with small cumulative clock-rate mismatch. | 99.1% | Sum of aligned Camera A segment durations ÷ 15.2035 s × 100, capped at 100%. |

Sources: `edge_case_videos/ground_truth.json`, `results/orb_dynamic/orb_dynamic_results.csv`, and `results/orb_dynamic/orb_dynamic_segment_details.csv`.
