"""Write targeted end-frame edit prompts for visual review (no API calls)."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "_storage/three_use_case_demos/case1_substyles/minimal"
PROMPTS = BASE / "preview_end_prompts"

INVARIANT = (
    "Image 1 is the opening frame of this exact shot and the EDIT TARGET. "
    "Create the closing frame, about four seconds later. Preserve the same "
    "16:9 framing, original flat hand-drawn editorial vector style, line "
    "weight, palette, characters, and overall location. The requested visual "
    "change MUST be clearly noticeable when the two frames are viewed at "
    "thumbnail size; do more than move an entire figure a few pixels. "
    "Change only the described objects and their action state. Keep the "
    "bottom 12 percent quiet for subtitles. No words, letters, numbers, "
    "labels, fake writing, logos, or watermarks. "
)

CHANGES = {
    1: "The incoming loose opportunity cards have visibly finished moving into three clean organized rows with equal spacing. The amber idea card with the lightbulb is now lifted out and enlarged near the center-right as the selected card. Dashed incoming arrows end at the organized groups. Keep the other icon cards, no new icons.",
    2: "The single amber idea card has visibly traveled along the dashed path from the far left to the storefront at the far right. The exploration magnifier and blueprint stations are now behind it and have brief teal/amber activation rays. Keep all stations in their original places; do not add a character.",
    3: "Make a clearly different final composition: the three portfolio tiles that were held at the outer edges are now fully placed INSIDE the circular council ring at three evenly spaced positions around the central wheel. The hands have visibly pulled back from the ring. Rotate the large central steering wheel a quarter turn clockwise and redraw the outer arrows as one bold clockwise flow. Preserve exactly three tiles and the same pale blue background.",
    4: "The customer still points at the missing component while the researcher now leans much closer and holds the magnifying glass directly over the empty machine slot. The slot has a bright amber outline and a larger amber discovery halo. Do not fill the need yet. Keep the two original characters only.",
    5: "The three awkward process cubes on the left have separated and moved visibly to the right, reforming as a clean straight teal-amber-cream chain. The left old pathway has faded to a faint outline. The compass has turned to point at the new chain. Keep exactly three cubes.",
    6: "The amber opportunity card is now fully across the stage gate on the right and resting on the blueprint. The gate has swung open wider; one unselected card has curved back toward exploration, while the third stays queued left. Preserve the stage gate and exactly three cards.",
    7: "The hands have placed the teal gear and amber curved piece together into the central blueprint object. The object is now a clear assembled abstract prototype; short activation rays show the gear turning. Preserve the close-up hand composition, no new machinery or words.",
    8: "The two teal project cards have visibly moved farther along their horizontal lanes and their progress bars have lengthened. The amber stalled lane has stayed in place and its blocker icon is highlighted more clearly. Keep exactly three lanes; no extra icons or numerical values.",
    9: "Several resource tokens have finished moving from the left pool into the under-supported amber project container. The amber container now has more tokens and a visibly longer progress indicator; the balance beam below has returned close to level. Other containers remain recognizable and in place.",
    10: "Make a clearly different final composition: the small teal innovation object has run from the workshop doorway on the far left to the market at the far RIGHT, where it now stands beside the storefront and people. Expand the amber value ripple to cover most of the market scene, and show several people/business pictograms responding to it. Leave a visible empty trail between the workshop and its new location. Preserve the same abstract object identity; do not invent a named commercial product.",
    11: "The central abstract innovation package has split into two matching packages, one now inside the cement/concrete operations workflow and one inside the building-materials workflow. Workers visibly handle the packages at different stations. Preserve the two distinct workspaces and the original simplified workers; no new product claims.",
    12: "The three feedback pictogram cards have arrived and settled in a neat group at left. At right, the bar chart now has clearly taller completed bars and the trend line has drawn fully across the chart. The amber connector links both sides. No numbers or labels.",
    13: "Dots have visibly moved among the three portfolio columns so the distribution differs from the first frame. The sparse column's empty gap is now circled by a prominent amber magnifier halo. The small line graph below has a clearly extended trend line. Keep graph geometry simple and no numerical labels.",
    14: "Make the movement obvious at thumbnail size: move the teal person-icon card from near the center all the way to the far LEFT advance-arrow destination. Move the small cream learning card from center up to the TOP return-loop destination. Keep the amber stop card at the far right. Rotate the large steering dial at the bottom by a clear quarter turn, with the hands changing grip. Keep exactly three curved decision paths and the pale blue background.",
    15: "The stop gate has closed on the leftmost rejected idea card. Its resource tokens have visibly flowed back into the shared center pool. The two continuing routes now form a complete circular exploration-development-deployment loop around the pool, with all three existing icon stations settled in a clean final composition. No text.",
}


def main() -> None:
    PROMPTS.mkdir(parents=True, exist_ok=True)
    for number, change in CHANGES.items():
        (PROMPTS / f"shot{number:02d}_end.txt").write_text(
            INVARIANT + "\nClosing-frame change: " + change, encoding="utf-8"
        )
    print(f"Wrote {len(CHANGES)} end-frame prompts in {PROMPTS}")


if __name__ == "__main__":
    main()
