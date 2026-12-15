from h3_image_studio import config, enhancer, workflows


def _classes(graph):
    return {n["class_type"] for n in graph.values()}


def test_text_to_image_graph_has_no_pictures_and_no_lora():
    graph, out = workflows.generate_graph(mode=enhancer.TEXT_TO_IMAGE, prompt="a fox", width=1024, height=1024,
                                          seed=7, steps=6, cfg=1.0, pictures=[])
    assert "LoraLoaderModelOnly" not in _classes(graph) and "LoadImage" not in _classes(graph)
    sampler = graph["sampler"]["inputs"]
    assert sampler["model"] == ["unet", 0]
    assert (sampler["sampler_name"], sampler["scheduler"], sampler["steps"], sampler["cfg"], sampler["seed"]) == \
           ("euler", "simple", 6, 1.0, 7)
    assert graph["negative"]["inputs"]["conditioning"] == ["conditioning", 0]
    assert graph[out]["class_type"] == "PreviewImage"


def test_edit_graph_feeds_pictures_in_order():
    graph, _ = workflows.generate_graph(mode=enhancer.EDIT, prompt="red", width=1024, height=768, seed=1, steps=6,
                                        cfg=1.0, pictures=["a.png", "b.png"])
    cond = graph["conditioning"]["inputs"]
    assert cond["images.image_1"] == ["picture1", 0] and cond["images.image_2"] == ["picture2", 0]
    assert graph["picture2"]["inputs"]["image"] == "b.png"
    assert graph["sampler"]["inputs"]["model"] == ["unet", 0]


def test_swap_graph_samples_with_the_lora_model():
    graph, _ = workflows.generate_graph(mode=enhancer.SWAP, prompt="swap", width=1024, height=768, seed=1, steps=6,
                                        cfg=1.0, pictures=["a.png", "b.png"])
    assert graph["lora"]["inputs"]["lora_name"] == config.SWAP_LORA
    assert graph["sampler"]["inputs"]["model"] == ["lora", 0]


def test_enhance_graph_reads_the_text_node_and_passes_the_system_prompt():
    graph, out = workflows.enhance_graph(system_prompt="SYS", prompt="P", seed=3, pictures=["a.png"])
    assert graph["system"]["inputs"]["value"] == "SYS"
    gen = graph["generate"]["inputs"]
    assert gen["system_prompt"] == ["system", 0] and gen["images.image1"] == ["picture1", 0]
    assert gen["sampling_mode"] == "on" and gen["sampling_mode.top_k"] == 20
    assert graph[out]["inputs"]["source"] == ["generate", 0]
