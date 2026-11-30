"""Write GPT Image edit prompts for the case 1 visual storyboard (no API calls)."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "_storage/three_use_case_demos/case1_substyles/minimal"
PROMPTS = BASE / "preview_edit_prompts"

STYLE = (
    "Image 1 is a STYLE REFERENCE ONLY. Do not reuse its idea cards, clusters, "
    "or layout unless requested below. Create an entirely new 16:9 composition "
    "for another shot of the SAME animated educational video. Preserve only "
    "the original flat hand-drawn editorial vector style: clean dark charcoal "
    "single-weight outlines, simple confident shapes, flat amber-yellow and "
    "teal accents, warm off-white or the specified lightly tinted backdrop, "
    "generous whitespace. No photographic detail, 3D, gradients, glossy "
    "effects, tiny texture, or app screenshot. Give the image a clear focal "
    "action and ample visual room for that action to evolve in the video. "
    "Keep the bottom 12 percent quiet for subtitles. No words, letters, "
    "numbers, labels, fake writing, logos, watermarks, or brand marks. "
    "Original characters and layout; do not copy a YouTube video's character. "
)

SCENES = {
    2: "Wide clean white slide with a sweeping left-to-right hand-drawn path. One amber idea card enters from the left. Along the path are three visually distinct stations: an exploratory magnifying glass and seed, an abstract blueprint/prototype, and a simple storefront/value symbol. The card is at the very beginning of its journey; each station is positioned to allow it to visibly travel across the canvas. No people. A pale amber panel appears behind the final station.",
    3: "Pale blue backdrop. Top-down view of a round council table with three DIFFERENT portfolio tiles around it, one represented by a leaf icon, one by a construction block, one by a rising curve. Three simplified hands are in the act of placing these tiles into a shared ring. Several arrows initially point in different directions. One large amber steering dial is at the center. No full-body presenter; clean airy layout.",
    5: "Pale yellow split composition. On the left, an old process is built from three flat charcoal-outlined boxes connected in an awkward path; on the right, the same components are lifting and rearranging into a cleaner new pathway, with plenty of empty space. Above, a simple council compass arrow points toward the emerging model. No person, no sticky-note clusters, no text.",
    6: "White slide with a large physical stage gate in the center, like a friendly architectural arch made from simple flat shapes. Three distinct opportunity cards queue on the exploration side; one amber card is starting to move through the open gate toward a clean blueprint on the development side, while the other cards remain behind. Wide clear direction of travel, no people, no labels.",
    7: "Soft coral-tinted workshop slide. Two simplified human hands actively assemble an abstract prototype from a few large flat pieces over an uncluttered blueprint sheet. One teal gear and one amber enabler piece are visibly about to click into place. Focus on the action and object, not on a standing person. Use the same thick simple vector line style as Image 1; no tiny realistic machinery.",
    8: "Cool pale blue slide with a large simple portfolio board, three horizontal project lanes and pictogram cards traveling along them. Each lane has a clean horizontal progress bar at a different length. The bottom lane is paused with a glowing amber blocker, the others advance in teal. Visible whitespace around the board, no people, no app screenshot, no numerical scales, no text.",
    9: "Warm cream slide. At left is a shared pool of simple round resource tokens. At right are three large abstract project containers with visibly different token levels; one stalled amber project receives a supportive teal tool icon. Several tokens are mid-flight from the pool to the stalled project. A simple balance beam at the bottom tilts toward the under-supported side. No people, no numeric labels.",
    10: "White-to-soft-gold educational slide. An abstract completed prototype is in motion through a large workshop doorway on the left into a spacious market landscape on the right. The object transforms into a usable product/service symbol and sends a restrained amber value ripple outward. Show a genuine change of environment from workshop to market, not a repeated set of cards. No named real product or person.",
    11: "Wide split scene with two distinct flat illustration environments: on the left a simplified cement-and-concrete operations workspace, on the right a building-materials workspace. An abstract innovation package is branching toward each team. Small simplified workers actively receive and move it into their workflows; no large standing presenter. Cohesive amber, teal, charcoal palette, slightly different pale background color in each half. No specific invented product and no text.",
    12: "Pale mint slide showing monitoring in action. On the left, three large qualitative feedback cards with only pictogram faces, no writing. On the right, a clean unlabeled bar chart is just beginning to grow, and a single trend line is partially drawn. An amber connector links feedback and graph into one integrated view. Graph geometry simple and coherent, no invented numerical values, no person, no software screenshot.",
    13: "Warm white slide with a large three-column portfolio balance graphic and a small trend graph below, all rendered as simple tactile flat vector shapes. Dots stream into the columns. One column is visibly crowded while another is sparse; the sparse gap is circled by an amber magnifying halo. One graph line is still being drawn. No axis numbers, labels, or fake writing. No person.",
    14: "Pale blue top-down council desk, not the same composition as shot 3. Three wide curved decision lanes start from an amber idea card at the center and travel to three different pictogram destinations: forward arrow, looping learning arrow, and stop symbol. Simplified hands turn a large steering dial, and two cards are already beginning to move along different lanes. Strong visual motion and plenty of whitespace. No lettering or full-body figures.",
    15: "Soft cream closing slide. One idea card reaches a clearly drawn stop gate; its small resource tokens flow back into a shared pool. Behind it, two continuing paths complete a readable circular visual loop from exploration to development to deployment using icon-only stations. The final composition should feel resolved and spacious, suitable for a one-second hold at the end. No person, no words, no logos.",
}


def main() -> None:
    PROMPTS.mkdir(parents=True, exist_ok=True)
    for number, scene in SCENES.items():
        (PROMPTS / f"shot{number:02d}.txt").write_text(STYLE + "\nScene: " + scene, encoding="utf-8")
    print(f"Wrote {len(SCENES)} prompts in {PROMPTS}")


if __name__ == "__main__":
    main()
