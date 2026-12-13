from hippo_data import get_dataset

item = get_dataset("train")[0]
for k in ("image", "label"):
    t = item[k].as_tensor()
    print(k, tuple(t.shape), t.dtype, t.numel() * t.element_size() / 1e6, "MB")
