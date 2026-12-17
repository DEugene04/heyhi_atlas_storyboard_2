# Prompt templates

These files are the MiniMax-H3-Image prompt-enhancer templates, copied unchanged from
[SatoDive/Minimax-H3_Image_Studio-SatoDive](https://github.com/SatoDive/Minimax-H3_Image_Studio-SatoDive)
(`h3img/prompts/`, MIT License, Copyright (c) 2026 SatoDive). `swap_task.txt`, `swap_system_prompt.txt`,
`detailed_system_prompt.txt` and `t2i_detailed_task.txt` are that author's additions to the official MiniMax
templates (`t2i_task.txt`, `edit_task.txt`, `system_prompt.txt`).

## Local changes
- `tag_rules.txt` is ours: every character, object and background is defined once as `<Subject N>` / `<Object N>` /
  `<Background N>` (each kind numbered from 1) and afterwards referred to only by that tag. It is inserted into
  `t2i_task.txt` and `t2i_detailed_task.txt` at their `{tag_rules}` marker (by `enhancer.task_template`); the detailed one
  also has a `[Tags]` section and a rewritten example, the rest of both is unchanged.
- `edit_tag_kinds.txt` is ours: the same three kinds for the edit template, which has its own `<Subject N>` convention
  for source-derived elements. It is inserted into `edit_task.txt` at a `{tag_rules}` marker before "## Output contract".
- `swap_task.txt` is the swap LoRA's short training format, so it is not changed.
