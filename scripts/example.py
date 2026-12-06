"""Render an original two-plane calibration plate for the public demo."""
from PIL import Image, ImageDraw, ImageFilter
import math
from pathlib import Path

size = (901, 481)
sky = Image.new("RGB", size, "#f3b790")
d = ImageDraw.Draw(sky)
d.ellipse((650, 44, 748, 142), fill="#ffefd3")
for layer, color in enumerate(["#a98485", "#786f7b", "#475866"]):
    ridge = [(x, int(182+layer*40+45*math.sin(x/115+layer)+19*math.sin(x/41))) for x in range(-1, 905)]
    d.polygon(ridge + [(905,481),(0,481)], fill=color)
    for x,y in ridge[::7]:
        d.line((x,y+6,x-16,y+33), fill=("#c8988b","#92818a","#667887")[layer], width=1)
trees = Image.new("RGBA", size)
d = ImageDraw.Draw(trees)
for x, y, h in [(35,470,284),(109,438,180),(182,477,350),(290,489,220),(797,480,142),(870,490,222)]:
    d.line((x,y,x,y-h), fill="#193f40",width=5)
    for j in range(8,h,5):
        width = j*.21*(.72+.28*math.cos(j))
        d.line((x-width,y-h+j+width*.6,x,y-h+j,x+width,y-h+j+width*.6), fill="#143f40",width=3)
for name,background,foreground in [("near",sky.filter(ImageFilter.GaussianBlur(3)),trees),("far",sky,trees.filter(ImageFilter.GaussianBlur(3)))]:
    out = Image.alpha_composite(background.convert("RGBA"),foreground)
    out.convert("RGB").save(Path("assets") / f"{name}.png")
