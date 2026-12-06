# Icons

The extension icons are the troll emoji (U+1F9CC) from
[Noto Emoji](https://github.com/googlefonts/noto-emoji) by Google, file
`2D/png/512/emoji_u1f9cc.png`, used under the
[Apache License 2.0](https://github.com/googlefonts/noto-emoji/blob/main/LICENSE).
They were resized to 16, 48 and 128 px with no other changes:

```bash
for n in 16 48 128; do sips -z $n $n emoji_u1f9cc.png --out icon$n.png; done
```
