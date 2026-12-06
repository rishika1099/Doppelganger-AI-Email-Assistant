# Icons

The extension icon is a robot drafting at a laptop. The original 512 px illustration, supplied by the
project owner, is kept at `design/robot.png`. Its author still needs to be credited here: check the
license on the page it was downloaded from before publishing the extension.

The three sizes were cropped to the artwork and resized with Lanczos:

```python
from PIL import Image
im = Image.open("design/robot.png").convert("RGBA")
l, t, r, b = im.getbbox()
side = max(r - l, b - t)
sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
sq.alpha_composite(im.crop((l, t, r, b)), ((side - (r - l)) // 2, (side - (b - t)) // 2))
for n in (16, 48, 128):
    sq.resize((n, n), Image.LANCZOS).save(f"extension/icons/icon{n}.png")
```
