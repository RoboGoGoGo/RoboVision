# Does visual review help place kitchen objects?

A development comparison on eight local kitchen photos used the same 76 difficult detections for every method. These included 47 poorly aligned placements and 29 unplaced portable objects. The camera, masks and original GGG assets came from saved fitted scenes. Each method started from the same room and considered edits in sequence. An accepted move changes the free space available for later proposals.

| Method | Moves | Additions | Declined or rejected | No candidate | Mean mask IoU | Passed 100 steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original fit | — | — | — | — | 0.0913 | 8/8 |
| Geometry | 12 | 2 | 0 | 62 | 0.1405 | 8/8 |
| Geometry with refitting | 19 | 3 | 1 | 53 | 0.1938 | 8/8 |
| Qwen3-VL-2B-Instruct | 8 | 2 | 4 | 62 | 0.1217 | 8/8 |
| Qwen3-VL-4B-Instruct | 0 | 0 | 15 | 61 | 0.0913 | 8/8 |

Geometry selected the highest-scoring available placement. The refitting run also searched orientations, category sizes and shelf levels. One proposed change failed physics validation and was rejected. The additional search was developed using these same eight photos. Both vision-language models saw the source image, a marked crop and matching crops of the current and proposed renders. Each model call had a single alternative to the current placement, so this tested acceptance and abstention only. All 29 replies were valid integers. The 4B model consistently chose to abstain with this prompt. Both additions accepted by the 2B model (a kettle and an apple) remain hypotheses. The apple region overlaps a flower arrangement, so the object identity is particularly uncertain.

The score averages projected part-mask overlap on the source photo, counting unplaced detections as zero. It includes unchanged cases. Geometry searches for this overlap, which favors that method. No independent views, surveyed positions or robot manipulation trials were available for these rooms. The short simulation tests contact and drift. These results support keeping model review optional and testing against unseen views before making claims about 3D accuracy.

## Repeat the comparison

Use the [local review setup](../README.md#review-kitchen-placements-with-a-local-vision-language-model) with an input folder containing one saved kitchen directory per photo. This run used the [2B weights](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) and [4B weights](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17), Transformers 4.57.6, PyTorch 2.7.1 and an RTX A6000. The local photos, weights and generated rooms are excluded from the repository.

```bash
robovision kitchen-review runs/kitchen-fitted/* --geometry-only --projection -o runs/kitchen-review-geometry
robovision kitchen-review runs/kitchen-fitted/* --geometry-only --refit --projection -o runs/kitchen-review-refit
for size in 2B 4B; do
  robovision kitchen-review runs/kitchen-fitted/* --projection --device cuda \
    --model-dir "build/models/Qwen3-VL-${size}-Instruct" -o "runs/kitchen-review-${size}"
done
python examples/evaluate_kitchen_review.py runs/kitchen-fitted \
  runs/kitchen-review-geometry runs/kitchen-review-refit runs/kitchen-review-2B runs/kitchen-review-4B
```

The [evaluation script](../examples/evaluate_kitchen_review.py) checks source recording IDs, camera parameters, frame checksums and decision sets. It recomputes overlap from the saved assets and reads the recorded physics results. See the [output summary](kitchen-review.json) for the room names and counts.

## Four additional photos

In a separate fitting check, one of four initial rooms passed validation. After detecting shared table and countertop masks, merging nearly identical island and cabinet masks and flagging a narrow panel that intersected a perpendicular cabinet, all four passed. Placed detections fell from 81 to 77. One sink lost its proposed support and remained unplaced. The four rooms informed the fitting changes and are excluded from the model comparison.
