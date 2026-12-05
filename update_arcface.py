#!/usr/bin/env python3
"""Update arcface_head.py to accept margin and scale kwargs."""
with open("c:\\Users\\tejas\\Documents\\cow\\cattle_biometric\\arcface_head.py", "r") as f:
    content = f.read()

# Replace the __init__ signature and body to accept margin/scale as aliases
old_init = """    def __init__(self, in_features: int, out_features: int, s: float = 30.0, m: float = 0.5, easy_margin: bool = False):
        super().__init__()
        self.s = s
        self.m = m
        self.easy_margin = easy_margin
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=1.0)
        self.weight.data = F.normalize(self.weight, p=2, dim=1)"""

new_init = """    def __init__(
        self, in_features: int, out_features: int, s: float = 30.0, m: float = 0.5, easy_margin: bool = False, **kwargs
    ):
        # Accept margin/scale as keyword argument aliases for backward compatibility
        margin = kwargs.pop("margin", None)
        scale = kwargs.pop("scale", None)
        if margin is not None:
            m = margin
        if scale is not None:
            s = scale
        super().__init__()
        self.s = s
        self.m = m
        self.easy_margin = easy_margin
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=1.0)
        self.weight.data = F.normalize(self.weight, p=2, dim=1)"""

content = content.replace(old_init, new_init)

with open("c:\\Users\\tejas\\Documents\\cow\\cattle_biometric\\arcface_head.py", "w") as f:
    f.write(content)

print("Updated arcface_head.py")