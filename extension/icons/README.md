# Icons

The extension icon shows a person and their AI twin. It is based on a twin-avatar icon supplied by the
project owner, edited for Doppelgänger: black outlines, eye highlights and rosier blush. The full-size
source is `design/twin-icon-cute.png` (512 px, transparent background).

The three sizes were made from that source with a Lanczos resize:

```python
from PIL import Image
im = Image.open("design/twin-icon-cute.png")
for n in (16, 48, 128):
    im.resize((n, n), Image.LANCZOS).save(f"extension/icons/icon{n}.png")
```
