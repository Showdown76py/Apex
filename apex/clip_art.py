"""Draw dashboard instruments for exported clips."""

from functools import lru_cache

from PIL import Image, ImageDraw


def _spoke(g, mirror):
    def points(pairs):
        return [(512 - x if mirror else x, y) for x, y in pairs]

    g.polygon(
        points([(57, 203), (79, 220), (183, 214), (205, 327), (92, 290), (55, 317)]), fill="#252b31"
    )
    g.line(points([(67, 280), (98, 279), (174, 302)]), fill="#939da5", width=7)
    g.line(points([(71, 226), (124, 226), (157, 223)]), fill="#464d53", width=4)
    x = 396 if mirror else 116
    g.rounded_rectangle((x - 14, 235, x + 14, 266), radius=8, fill="#11181e")
    g.rounded_rectangle((x - 10, 238, x + 10, 261), radius=6, fill="#4b5259")
    g.line((x - 6, 249, x + 6, 249), fill="#7d878e", width=3)


@lru_cache(1)
def _wheel():
    # Rotate before downsampling to smooth the edges.
    image = Image.new("RGBA", (512, 512))
    g = ImageDraw.Draw(image)
    g.ellipse((17, 17, 495, 495), outline="#15191e", width=53)
    g.ellipse((19, 19, 493, 493), outline="#30363c", width=43)
    g.ellipse((23, 23, 489, 489), outline="#40474d", width=4)
    for start in (12, 192):
        g.arc((31, 31, 481, 481), start, start + 62, fill="#363c42", width=15)
    g.arc((17, 17, 495, 495), 266, 274, fill="#2975ef", width=52)
    g.polygon(
        [(174, 299), (338, 299), (302, 388), (289, 452), (223, 452), (210, 388)], fill="#171c21"
    )
    g.line(
        [(184, 313), (217, 387), (230, 439), (282, 439), (295, 387), (328, 313)],
        fill="#a5aeb7",
        width=8,
        joint="curve",
    )
    g.polygon([(210, 328), (302, 328), (274, 420), (238, 420)], fill="#30383e")
    _spoke(g, mirror=False)
    _spoke(g, mirror=True)
    g.rounded_rectangle((153, 182, 359, 339), radius=60, fill="#171b1f")
    g.rounded_rectangle((155, 178, 357, 335), radius=60, fill="#343a40")
    g.rounded_rectangle((158, 179, 354, 331), radius=58, outline="#444b51", width=3)
    g.polygon([(229, 270), (250, 229), (260, 229), (241, 270)], fill="#c9d1da")
    g.polygon([(267, 230), (286, 270), (274, 270), (261, 242)], fill="#c9d1da")
    return image


@lru_cache(160)
def wheel(degrees):
    return (
        _wheel()
        .rotate(degrees, resample=Image.Resampling.BICUBIC)
        .resize((128, 128), Image.Resampling.LANCZOS)
    )


@lru_cache(4)
def indicator(right, lit):
    img = Image.new("RGBA", (144, 104))
    points = [(4, 52), (66, 3), (66, 30), (140, 30), (140, 74), (66, 74), (66, 101)]
    if right:
        points = [(144 - x, y) for x, y in points]
    ImageDraw.Draw(img).polygon(points, fill="#009963" if lit else "#b1d6c6")
    return img.resize((36, 26), Image.Resampling.LANCZOS)


@lru_cache(192)
def car(width, lamps=0):
    img = Image.new("RGBA", (120, 244))
    g = ImageDraw.Draw(img)
    g.rounded_rectangle((4, 5, 116, 242), radius=34, fill="#00000032")
    g.rounded_rectangle((10, 1, 110, 239), radius=32, fill="#b1bac5", outline="#657381", width=3)
    g.rounded_rectangle((15, 5, 105, 234), radius=30, fill="#e1e6ec")
    g.rounded_rectangle((23, 10, 97, 228), radius=26, fill="#f7fafc")
    for x in (13, 86):
        g.rounded_rectangle((x, 33, x + 21, 39), radius=3, fill="#ffffff")
        g.rounded_rectangle((x, 210, x + 21, 220), radius=4, fill="#da4248")
    for bit, x in ((1, 8), (2, 87)):
        if lamps & bit:
            for y in (28, 207):
                g.rounded_rectangle((x, y, x + 25, y + 16), radius=5, fill="#ffae00")
    g.rounded_rectangle((0, 82, 120, 95), radius=6, fill="#8994a1")
    g.rounded_rectangle((17, 53, 103, 196), radius=32, fill="#1a2734")
    g.polygon([(21, 76), (99, 76), (92, 104), (28, 104)], fill="#43586b")
    g.rounded_rectangle((28, 99, 92, 167), radius=12, fill="#273744", outline="#111d28", width=4)
    g.rounded_rectangle((34, 168, 86, 184), radius=8, fill="#3b5062")
    g.line((35, 228, 85, 228), fill="#acb8c2", width=4)
    return img.resize((width, 2 * width), Image.Resampling.LANCZOS)
