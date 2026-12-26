"""MEASUREMENT ONLY. Hand-written programs for 40 random ARC-AGI-1 EVALUATION tasks, with the functions and
constants of re-arc/dsl.py alone. They go into NO training, and NO word is added to any list because of them.
Written from the demonstrations and the test inputs; the test outputs were never opened.
"""
from dsl import *


def solve_845d6e51(I):
    """shapes above the 5-line are keys; a 3-shape takes the colour of the key it equals after turning or mirroring"""
    objs = objects(I, T, F, T)
    threes = colorfilter(objs, THREE)
    keys = difference(difference(objs, threes), colorfilter(objs, FIVE))
    f2 = astuple(identity, hmirror)
    f4 = combine(f2, astuple(vmirror, compose(hmirror, vmirror)))
    f8 = combine(f4, apply(rbind(compose, dmirror), f4))
    norm = compose(normalize, toindices)
    forms = lbind(rapply, apply(lbind(compose, norm), f8))
    test = chain(rbind(compose, norm), lbind(rbind, contained), forms)
    key = compose(lbind(extract, keys), test)
    paintit = fork(recolor, compose(color, key), identity)
    return paint(I, mapply(paintit, threes))


def solve_f83cb3f6(I):
    """pixels fall onto the line of 8s, one per place and side, those that meet a gap are lost"""
    turn = branch(portrait(ofcolor(I, EIGHT)), dmirror, identity)
    G = turn(I)
    line = ofcolor(G, EIGHT)
    c = other(remove(ZERO, palette(I)), EIGHT)
    pix = ofcolor(G, c)
    hits = lbind(intersection, pix)
    above = sfilter(line, chain(size, hits, rbind(shoot, UP)))
    below = sfilter(line, chain(size, hits, rbind(shoot, DOWN)))
    clean = fill(G, ZERO, pix)
    return turn(fill(clean, c, combine(shift(above, UP), shift(below, DOWN))))


def solve_90347967(I):
    """half turn of the figure about its 5"""
    objs = objects(I, F, T, T)
    fig = first(objs)
    turned = hmirror(vmirror(fig))
    five = rbind(sfilter, matcher(first, FIVE))
    off = subtract(ulcorner(five(fig)), ulcorner(five(turned)))
    return paint(cover(I, fig), shift(turned, off))


def solve_0f63c0b9(I):
    """each row belongs to the nearest seed, upper one at a tie; sides, seed rows, top and bottom are drawn"""
    seeds = order(objects(I, T, F, T), uppermost)
    nearest = chain(lbind(argmin, seeds), lbind(lbind, manhattan), hfrontier)
    tint = fork(astuple, compose(color, nearest), identity)
    cells = combine(box(asindices(I)), mapply(compose(hfrontier, ulcorner), objects(I, T, F, T)))
    return paint(I, apply(tint, cells))


def solve_55783887(I):
    """1s on a common diagonal are joined; a 6 on that line sends the other diagonal through the grid"""
    ones = ofcolor(I, ONE)
    line = merge(prapply(connect, ones, ones))
    hit = intersection(line, ofcolor(I, SIX))
    d1 = fork(combine, rbind(shoot, UNITY), rbind(shoot, NEG_UNITY))
    d2 = fork(combine, rbind(shoot, UP_RIGHT), rbind(shoot, DOWN_LEFT))
    cross = compose(rbind(argmin, compose(size, lbind(intersection, ones))), fork(astuple, d1, d2))
    return fill(fill(I, ONE, line), SIX, mapply(cross, hit))


def solve_ac3e2b04(I):
    """through each 3-box a line of 1s goes across, with a ring where it meets another line"""
    boxes = colorfilter(objects(I, T, F, T), THREE)
    mids = apply(center, boxes)
    along = palette(toobject(vfrontier(first(mids)), I))
    way = branch(contained(ZERO, along), vfrontier, hfrontier)
    rays = mapply(way, mids)
    cross = difference(intersection(rays, ofcolor(I, TWO)), mids)
    return fill(underfill(I, ONE, rays), ONE, mapply(neighbors, cross))


def solve_a3f84088(I):
    """rings inward 5 2 5 0 by distance to the frame. Demonstration 0 (frame of 9) keeps its middle cell 0 where
    demonstration 3 (frame of 17) has 5 at the same step: written in as an exception"""
    frame = ofcolor(I, FIVE)
    far = compose(rbind(manhattan, frame), initset)
    h = height(frame)
    stop = branch(equality(h, NINE), FOUR, h)
    inside = backdrop(frame)
    fives = sfilter(inside, compose(rbind(contained, interval(ZERO, stop, TWO)), far))
    twos = sfilter(inside, compose(rbind(contained, interval(ONE, h, FOUR)), far))
    return fill(fill(I, FIVE, fives), TWO, twos)


def solve_8a371977(I):
    """black rooms: outer ones 2, inner ones 3"""
    rooms = colorfilter(objects(I, T, F, F), ZERO)
    rim = box(merge(rooms))
    outer = mfilter(rooms, matcher(rbind(manhattan, rim), ZERO))
    return fill(replace(I, ZERO, THREE), TWO, outer)


def solve_64a7c07e(I):
    """each thing moves right by its own width"""
    objs = objects(I, T, T, T)
    go = fork(shift, identity, compose(tojvec, width))
    return paint(cover(I, merge(objs)), mapply(go, objs))


def solve_9def23fe(I):
    """the 2-block sends its rows and columns out where no pixel stands in the way"""
    block = ofcolor(I, TWO)
    noise = ofcolor(I, leastcolor(I))
    rays = prapply(shoot, block, dneighbors(ORIGIN))
    free = matcher(compose(size, lbind(intersection, noise)), ZERO)
    return fill(I, TWO, mfilter(rays, free))


def solve_79369cc6(I):
    """the 4/6 tile; places whose 6s lie as in the tile, turned or mirrored, get its 4s
    (a border of two cells is laid round the grid, the tile may reach out of it)"""
    tile = subgrid(ofcolor(I, FOUR), I)
    two = fill(canvas(FOUR, add(shape(I), FOUR)), SIX, shift(ofcolor(I, SIX), TWO_BY_TWO))
    f2 = astuple(identity, hmirror)
    f4 = combine(f2, astuple(vmirror, rot180))
    f8 = combine(f4, apply(rbind(compose, dmirror), f4))
    back = compose(rbind(shift, invert(TWO_BY_TWO)), asobject)
    tiles = rapply(apply(lbind(compose, back), f8), tile)
    place = fork(mapply, lbind(lbind, shift), lbind(occurrences, two))
    return paint(I, merge(apply(place, tiles)))


def solve_c64f1187(I):
    """a coloured corner in a 2x2 block stands for the small shape beside that colour in the key"""
    fives = ofcolor(I, FIVE)
    area = backdrop(fives)
    top = fill(I, ZERO, area)
    marks = sfilter(toobject(area, I), compose(flip, compose(rbind(contained, astuple(ZERO, FIVE)), first)))
    where = chain(first, lbind(ofcolor, top), first)
    quad = asindices(canvas(ZERO, TWO_BY_TWO))
    form = chain(lbind(intersection, ofcolor(I, ONE)), lbind(shift, quad), compose(increment, where))
    off = fork(subtract, last, compose(rbind(add, TWO), where))
    draw = fork(recolor, first, fork(shift, form, off))
    return subgrid(fives, paint(top, mapply(draw, marks)))


def solve_4aab4007(I):
    """inside the frame a colour stands along each rising diagonal; holes take it, holes in the frame are redrawn"""
    all = asindices(I)
    holes = ofcolor(I, ZERO)
    inner = shift(all, THREE_BY_THREE)
    good = sfilter(toobject(inner, I), compose(flip, matcher(first, ZERO)))
    diag = fork(combine, rbind(shoot, UP_RIGHT), rbind(shoot, DOWN_LEFT))
    seen = chain(lbind(intersection, good), rbind(toobject, I), diag)
    tint = fork(astuple, compose(mostcolor, seen), identity)
    base = fill(replace(I, ZERO, ONE), FOUR, intersection(holes, shift(all, TWO_BY_TWO)))
    return paint(base, apply(tint, intersection(holes, inner)))


def solve_aab50785(I):
    """what stands between two 2x2 blocks of 8 on the same rows, one below the other"""
    eight = recolor(EIGHT, asindices(canvas(ZERO, TWO_BY_TWO)))
    locs = order(occurrences(I, eight), identity)
    a = first(locs)
    gap = subtract(first(remove(a, locs)), a)
    lefts = sfilter(locs, compose(rbind(contained, locs), rbind(add, gap)))
    dims = add(gap, double(DOWN_LEFT))
    cut = compose(rbind(lbind(crop, I), dims), rbind(add, ZERO_BY_TWO))
    return merge(apply(cut, lefts))


def solve_2a5f8217(I):
    """a 1-shape takes the colour of the other shape that is equal to it"""
    objs = objects(I, T, F, T)
    ones = colorfilter(objs, ONE)
    keys = difference(objs, ones)
    norm = compose(normalize, toindices)
    test = chain(rbind(compose, norm), lbind(lbind, equality), norm)
    key = compose(lbind(extract, keys), test)
    return paint(I, mapply(fork(recolor, compose(color, key), identity), ones))


def solve_5d2a5c43(I):
    """4 in the left or in the right half gives 8"""
    a = lefthalf(I)
    b = righthalf(I)
    cells = combine(ofcolor(a, FOUR), ofcolor(b, FOUR))
    return fill(canvas(ZERO, shape(a)), EIGHT, cells)


def solve_f5c89df1(I):
    """the 8-figure, taken about the 3, is stamped at every 2"""
    mid = first(ofcolor(I, THREE))
    fig = shift(ofcolor(I, EIGHT), invert(mid))
    return fill(canvas(ZERO, shape(I)), EIGHT, mapply(lbind(shift, fig), ofcolor(I, TWO)))


def solve_1d0a4b61(I):
    """wallpaper with holes: smallest shift that contradicts nothing, across and down, then copies"""
    known = sfilter(asobject(I), compose(flip, matcher(first, ZERO)))
    spots = toindices(known)
    nums = interval(ONE, multiply(TEN, THREE), ONE)
    same = compose(size, lbind(intersection, known))
    meet = chain(size, lbind(intersection, spots), toindices)
    fits = fork(equality, same, meet)
    goj = compose(lbind(shift, known), tojvec)
    goi = compose(lbind(shift, known), toivec)
    pj = extract(nums, compose(fits, goj))
    pi = extract(nums, compose(fits, goi))
    far = multiply(TEN, THREE)
    J = paint(I, mapply(goj, interval(invert(multiply(pj, TEN)), far, pj)))
    known2 = sfilter(asobject(J), compose(flip, matcher(first, ZERO)))
    goi2 = compose(lbind(shift, known2), toivec)
    return paint(J, mapply(goi2, interval(invert(multiply(pi, TEN)), far, pi)))


def solve_cfb2ce5a(I):
    """the 4x4 corner is mirrored into the other three; their two colours are given by the pixels that stand there"""
    dims = double(TWO_BY_TWO)
    tl = crop(I, UNITY, dims)
    step = increment(dims)
    a = apply(rbind(shift, astuple(ONE, FIVE)), partition(vmirror(tl)))
    b = apply(rbind(shift, astuple(FIVE, ONE)), partition(hmirror(tl)))
    c = apply(rbind(shift, step), partition(rot180(tl)))
    parts = combine(combine(a, b), c)
    tint = chain(maximum, palette, rbind(toobject, I))
    return paint(I, mapply(fork(recolor, tint, identity), parts))


def solve_52fd389e(I):
    """a 4-block gets a frame in the colour of its spots, as thick as there are spots"""
    objs = objects(I, F, F, T)
    spots = rbind(sfilter, compose(flip, matcher(first, FOUR)))
    n = compose(size, spots)
    vec = fork(astuple, n, n)
    wide = fork(combine, fork(shift, toindices, vec), fork(shift, toindices, compose(invert, vec)))
    halo = fork(recolor, compose(color, spots), compose(backdrop, wide))
    return paint(paint(I, mapply(halo, objs)), merge(objs))


def solve_b20f7c8b(I):
    """key figures on the 8-strip: a panel with a 1-figure becomes the colour of its key (turned or mirrored too),
    a plain panel becomes a 2-panel with the key figure of its colour in 1"""
    strip = ofcolor(I, EIGHT)
    KG = subgrid(strip, I)
    keys = fgpartition(KG)
    panels = objects(fill(I, ZERO, backdrop(strip)), F, F, T)
    plain = sfilter(panels, matcher(numcolors, ONE))
    drawn = difference(panels, plain)
    norm = compose(normalize, toindices)
    f2 = astuple(identity, hmirror)
    f4 = combine(f2, astuple(vmirror, compose(hmirror, vmirror)))
    f8 = combine(f4, apply(rbind(compose, dmirror), f4))
    fig = compose(norm, rbind(sfilter, matcher(first, ONE)))
    forms = compose(lbind(rapply, apply(lbind(compose, norm), f8)), fig)
    key = compose(lbind(extract, keys), chain(rbind(compose, norm), lbind(rbind, contained), forms))
    out1 = mapply(fork(recolor, compose(color, key), identity), drawn)
    shp = chain(normalize, lbind(ofcolor, KG), color)
    out2 = mapply(fork(shift, shp, compose(increment, ulcorner)), plain)
    return fill(paint(fill(I, TWO, merge(plain)), out1), ONE, out2)


def solve_e7b06bea(I):
    """the colour columns go into one column beside them, in turn, each run as long as the 5-bar"""
    bar = ofcolor(I, FIVE)
    n = size(bar)
    cols = objects(replace(I, FIVE, ZERO), T, F, T)
    left = leftmost(merge(cols))
    m = multiply(n, size(cols))
    run = mapply(lbind(shift, bar), apply(toivec, interval(ZERO, height(I), m)))
    down = chain(toivec, rbind(multiply, n), compose(rbind(subtract, left), leftmost))
    vec = compose(rbind(add, tojvec(decrement(left))), down)
    f = fork(recolor, color, compose(lbind(shift, run), vec))
    return paint(cover(I, merge(cols)), mapply(f, cols))


def solve_ca8f78db(I):
    """wallpaper with holes: smallest shift that contradicts nothing, across and down, then copies"""
    known = sfilter(asobject(I), compose(flip, matcher(first, ZERO)))
    spots = toindices(known)
    nums = interval(ONE, multiply(TEN, THREE), ONE)
    same = compose(size, lbind(intersection, known))
    meet = chain(size, lbind(intersection, spots), toindices)
    fits = fork(equality, same, meet)
    goj = compose(lbind(shift, known), tojvec)
    goi = compose(lbind(shift, known), toivec)
    pj = extract(nums, compose(fits, goj))
    pi = extract(nums, compose(fits, goi))
    far = multiply(TEN, THREE)
    J = paint(I, mapply(goj, interval(invert(multiply(pj, TEN)), far, pj)))
    known2 = sfilter(asobject(J), compose(flip, matcher(first, ZERO)))
    goi2 = compose(lbind(shift, known2), toivec)
    return paint(J, mapply(goi2, interval(invert(multiply(pi, TEN)), far, pi)))


def solve_2f0c5170(I):
    """the figure of one window goes into the other so that the two marks fall together"""
    windows = objects(I, F, F, T)
    a = argmax(windows, numcolors)
    b = argmin(windows, numcolors)
    full = rbind(sfilter, compose(flip, matcher(first, ZERO)))
    mark = full(b)
    fig = full(a)
    same = sfilter(fig, matcher(first, color(mark)))
    return subgrid(b, paint(I, shift(fig, subtract(ulcorner(mark), ulcorner(same)))))


def solve_67636eac(I):
    """the figures in a row, side by side in a wide grid and one below the other in a tall one"""
    turn = branch(portrait(I), identity, dmirror)
    G = turn(I)
    row = order(objects(G, T, T, T), uppermost)
    return turn(merge(apply(rbind(subgrid, G), row)))


def solve_1da012fc(I):
    """the marks in the 5-block give, in reading order, the colours of the figures outside"""
    area = backdrop(ofcolor(I, FIVE))
    objs = objects(I, T, T, T)
    within = sfilter(objs, matcher(rbind(manhattan, area), ZERO))
    figs = order(difference(objs, within), ulcorner)
    marks = order(sfilter(within, compose(flip, matcher(color, FIVE))), ulcorner)
    return paint(I, mpapply(recolor, apply(color, marks), figs))


def solve_ecaa0ec1(I):
    """the tile with its 4 is turned until the 4 stands in the middle of the other three 4s"""
    tile = combine(ofcolor(I, ONE), ofcolor(I, EIGHT))
    frame = outbox(tile)
    W = subgrid(frame, I)
    goal = center(difference(ofcolor(I, FOUR), backdrop(frame)))
    at = ulcorner(frame)
    turns = combine(astuple(identity, rot90), astuple(rot180, rot270))
    pick = extract(rapply(turns, W), matcher(rbind(index, subtract(goal, at)), FOUR))
    return paint(canvas(ZERO, shape(I)), shift(asobject(pick), at))


def solve_18419cfa(I):
    """the 2-figure in each 8-frame is completed so that it is mirrored in both axes of the frame"""
    frames = colorfilter(objects(I, T, F, T), EIGHT)
    room = compose(rbind(toobject, I), backdrop)
    both_ = fork(combine, hmirror, vmirror)
    one = compose(both_, room)
    two = compose(compose(hmirror, vmirror), room)
    cells = combine(mapply(one, frames), mapply(two, frames))
    return paint(I, sfilter(cells, matcher(first, TWO)))


def solve_6ea4a07e(I):
    """the empty cells take a colour that depends on the colour of the figure (8 to 2, 3 to 1, 5 to 4)"""
    c = other(palette(I), ZERO)
    new = branch(equality(c, EIGHT), TWO, branch(equality(c, THREE), ONE, FOUR))
    return fill(canvas(new, shape(I)), ZERO, ofcolor(I, c))


def solve_9c56f360(I):
    """the 3s slide left until something stops them"""
    free = fork(intersection, rbind(ofcolor, THREE), compose(rbind(shift, RIGHT), rbind(ofcolor, ZERO)))
    go = fork(combine, lbind(recolor, ZERO), compose(lbind(recolor, THREE), rbind(shift, LEFT)))
    step = fork(paint, identity, compose(go, free))
    slide = power(step, multiply(TEN, TWO))
    return slide(I)


def solve_bcb3040b(I):
    """the two 2s are joined; on the way 0 becomes 2 and 1 becomes 3"""
    ends = ofcolor(I, TWO)
    line = connect(first(ends), last(ends))
    return fill(fill(I, TWO, line), THREE, intersection(line, ofcolor(I, ONE)))


def solve_e619ca6e(I):
    """each block goes down in stairs to the left and to the right"""
    objs = objects(I, T, F, T)
    nums = interval(ZERO, multiply(TEN, THREE), ONE)
    steps = compose(rbind(apply, nums), lbind(lbind, multiply))
    right = compose(steps, shape)
    left = chain(steps, rbind(multiply, DOWN_LEFT), shape)
    arms = fork(mapply, lbind(lbind, shift), fork(combine, right, left))
    return fill(I, THREE, mapply(arms, objs))


def solve_1e81d6f9(I):
    """every pixel of the colour shown in the corner frame goes away, except the one shown"""
    c = index(I, UNITY)
    return fill(I, ZERO, remove(UNITY, ofcolor(I, c)))


def solve_770cc55f(I):
    """from the longer bar to the 2-line, the columns that both bars have become 4"""
    line = ofcolor(I, TWO)
    bars = objects(replace(I, TWO, ZERO), T, F, T)
    big = argmax(bars, size)
    small = argmin(bars, size)
    cols = intersection(mapply(vfrontier, toindices(big)), mapply(vfrontier, toindices(small)))
    area = backdrop(combine(toindices(big), line))
    return fill(I, FOUR, intersection(intersection(cols, area), ofcolor(I, ZERO)))


def solve_93b4f4b3(I):
    """each hole on the left takes the colour of the piece on the right that fits"""
    L = lefthalf(I)
    pieces = objects(righthalf(I), T, F, T)
    holes = colorfilter(objects(L, T, F, F), ZERO)
    norm = compose(normalize, toindices)
    test = chain(rbind(compose, norm), lbind(lbind, equality), norm)
    key = compose(lbind(extract, pieces), test)
    return paint(L, mapply(fork(recolor, compose(color, key), identity), holes))


def solve_68b67ca3(I):
    """every second row and column"""
    return downscale(I, TWO)


def solve_cd3c21df(I):
    """the figure that stands there only once"""
    figs = apply(normalize, totuple(objects(I, F, T, T)))
    one = leastcommon(figs)
    return paint(canvas(ZERO, shape(one)), one)


def solve_d56f2372(I):
    """the figure whose left is the mirror of its right"""
    objs = objects(I, T, T, T)
    return subgrid(extract(objs, fork(equality, identity, vmirror)), I)


def solve_45737921(I):
    """the two colours of each tile change places"""
    objs = objects(I, F, T, T)
    of = lbind(matcher, first)
    many = fork(sfilter, identity, compose(of, mostcolor))
    few = fork(sfilter, identity, compose(of, leastcolor))
    new = fork(combine, fork(recolor, leastcolor, many), fork(recolor, mostcolor, few))
    return paint(I, mapply(new, objs))


def solve_baf41dbf(I):
    """a side of the 3-frame moves out until it stands beside the 6 on that side; inner lines stay and grow.
    A 6 that comes level with the frame only after the first move is served by a second move"""
    fig = ofcolor(I, THREE)
    six = ofcolor(I, SIX)
    up = ulcorner(fig)
    lines = apply(rbind(shift, up), frontiers(subgrid(fig, I)))
    inner = sfilter(lines, compose(positive, compose(size, compose(rbind(difference, box(fig)), toindices))))
    v = mapply(compose(vfrontier, center), sfilter(inner, vline))
    h = mapply(compose(hfrontier, center), sfilter(inner, hline))
    level = fork(either, compose(rbind(hmatching, fig), initset), compose(rbind(vmatching, fig), initset))
    pull = fork(add, identity, chain(sign, rbind(gravitate, fig), initset))
    b1 = backdrop(combine(fig, apply(pull, sfilter(six, level))))
    level2 = fork(either, compose(rbind(hmatching, b1), initset), compose(rbind(vmatching, b1), initset))
    far = compose(flip, compose(rbind(adjacent, b1), initset))
    pull2 = fork(add, identity, chain(sign, rbind(gravitate, b1), initset))
    b2 = backdrop(combine(b1, apply(pull2, sfilter(sfilter(six, level2), far))))
    new = combine(box(b2), intersection(combine(v, h), b2))
    return fill(fill(I, ZERO, fig), THREE, new)
