"""FormulaRooms: endless training images made only from equations. No photo, no human label, no pretrained network.

Every pixel p has a viewing ray r = R K^-1 p. A room is a box, so the surface seen is where the ray leaves it:
    t* = min over faces with n.r > 0 of (d_n - n.o) / (n.r)
Furniture is a set of turned boxes and ellipsoids (nearest entry t < t*). Windows, doors, pictures and rugs are
rectangles on a face. Class, normal and depth therefore come from the formula and are exact.
Colours come from formulas too: planks, tiles, stripes, 1/f noise, and Lambert light with 1/d^2 falloff.
Any surface may get any pattern, so the network cannot name a surface from texture alone; it must use the geometry.
Idea after FractalDB (Kataoka et al.) and SegRCDB (Shinoda et al., ICCV 2023), but with the projective geometry of a room."""
import math
import torch

CLASSES = ("other object", "wall", "floor", "ceiling", "window/door/picture", "rug", "blob")  # ids 0..6


def U(g, a, b, *s): return a + (b - a) * torch.rand(*s, device=g.device, generator=g)


def rot(yaw, pitch, roll):
    c, s = torch.cos, torch.sin; o, z = torch.ones_like(yaw), torch.zeros_like(yaw)
    m = lambda *v: torch.stack(v, -1).view(-1, 3, 3)
    Y = m(c(yaw), z, s(yaw), z, o, z, -s(yaw), z, c(yaw)); P = m(o, z, z, z, c(pitch), -s(pitch), z, s(pitch), c(pitch))
    return Y @ P @ m(c(roll), -s(roll), z, s(roll), c(roll), z, z, z, o)


def pattern(g, u, v, M):
    """Colour (N,3,H,W) of M random materials per image, chosen by... each call paints ONE material per image at plane coordinates u, v (metres)."""
    n = u.shape[0]; e = lambda t: t.view(n, *([1] * (u.dim() - 1))); r = lambda a, b: e(U(g, a, b, n))
    kind = torch.randint(0, 6, (n,), device=g.device, generator=g)
    a = r(0, 1) * (torch.rand(n, device=g.device, generator=g) < .3).view(e(kind).shape) * math.pi; u, v = u * a.cos() - v * a.sin(), u * a.sin() + v * a.cos()
    w, l = r(.06, .5), r(.3, 2.); row = torch.floor(u / w); hsh = lambda x, y: torch.frac(torch.sin(x * 12.9898 + y * 78.233 + r(0, 9)) * 43758.5453).abs()
    col = torch.floor(v / l + hsh(row, row * 0)); fu, fv = torch.frac(u / w).abs(), torch.frac(v / l + hsh(row, row * 0)).abs()
    noise = 0.
    for k in range(5):  # 1/f noise: a sum of waves whose strength falls with frequency
        f = 2. ** k * r(.6, 1.6); th = r(0, 6.3); noise = noise + torch.sin(f * (u * th.cos() + v * th.sin()) * 3 + r(0, 6.3) + 1.5 * torch.sin(f * (v * th.cos() - u * th.sin()) * 2)) / 1.6 ** k
    noise = noise / 2.5; k = e(kind)
    grain = torch.sin(v * r(1, 3) + 25 * u + 3 * noise)
    val = torch.where(k == 0, 0 * u, torch.where(k == 1, hsh(row, col) - .5 + .25 * grain, torch.where(k == 2, .6 * (hsh(torch.floor(u / w), torch.floor(v / w)) - .5),
          torch.where(k == 3, (fu > .5).float() - .5, torch.where(k == 4, ((torch.floor(u / w) + torch.floor(v / w)) % 2) - .5, noise)))))
    line = torch.where(k == 1, ((fu < .04) | (fv < .01)).float(), torch.where(k == 2, ((fu < .05) | (torch.frac(v / w).abs() < .05)).float(), 0 * u))
    base = U(g, .15, .95, n, 1) * torch.ones(n, 3, device=g.device) + U(g, -.18, .18, n, 3) * (torch.rand(n, 1, device=g.device, generator=g) < .75); alt = U(g, -.35, .35, n, 3)
    x = lambda t: t.view(n, 3, *([1] * (u.dim() - 1)))
    c = x(base) + (val * r(.1, 1.))[:, None] * x(alt) + (noise * r(0, .06))[:, None] - (line * r(0, .35))[:, None]
    return c.clamp(.02, 1.)


@torch.no_grad()
def make(n, S, g, boxes=9, rects=7, blobs=3):
    """n images of S x S. Returns rgb in 0..255, class map, unit normal in camera axes, inverse depth."""
    D = g.device
    size = torch.stack([U(g, 2.2, 8, n), U(g, 2.2, 3.6, n), U(g, 2.5, 9, n)], 1)             # x width, y height, z depth
    cam = torch.stack([U(g, .08, .92, n) * size[:, 0], U(g, .25, .75, n) * size[:, 1], U(g, .02, .25, n) * size[:, 2]], 1)  # y measured UP
    R = rot(U(g, -.9, .9, n), U(g, -.2, .6, n), U(g, -.25, .25, n) * (torch.rand(n, device=D, generator=g) < .6))
    f = U(g, .45, 1.3, n).view(n, 1, 1); q = (torch.arange(S, device=D) + .5) / S - .5; yy, xx = torch.meshgrid(-q, q, indexing="ij")
    d = torch.stack([(xx / f), (yy / f), torch.ones(n, S, S, device=D)], 1); d = d / d.norm(dim=1, keepdim=True)
    r = torch.einsum("nij,njhw->nihw", R, d); r = torch.where(r.abs() < 1e-6, torch.full_like(r, 1e-6), r); E = lambda t: t.view(n, 3, 1, 1)
    # the room: each axis has one face in front of the ray
    ta = (torch.where(r > 0, E(size), torch.zeros_like(r)) - E(cam)) / r; t, ax = ta.min(1); P = E(cam) + t[:, None] * r
    up = torch.gather(r, 1, ax[:, None])[:, 0] > 0; face = ax * 2 + up                       # 2 = floor, 3 = ceiling, others are walls
    cls = torch.where(face == 2, 2, torch.where(face == 3, 3, 1)); nor = -torch.zeros_like(r).scatter_(1, ax[:, None], torch.sign(torch.gather(r, 1, ax[:, None])))
    img = torch.zeros_like(r); same = torch.rand(n, device=D, generator=g) < .8
    pu = torch.where(ax == 0, P[:, 2], P[:, 0]); pv = torch.where(ax == 1, P[:, 2], P[:, 1])
    wall = pattern(g, pu, pv, 1); wall2 = pattern(g, pu, pv, 1); ww = torch.where(same.view(n, 1, 1, 1) | (ax == 0)[:, None], wall, wall2)
    img = torch.where((cls == 1)[:, None], ww, torch.where((cls == 2)[:, None], pattern(g, pu, pv, 1), torch.where(U(g, 0, 1, n, 1, 1, 1) < .6, U(g, .6, 1, n, 1, 1, 1).expand_as(img), pattern(g, pu, pv, 1))))
    # rectangles lying on faces: windows, doors, pictures (walls) and rugs (floor)
    span_u = torch.where(ax == 0, size[:, 2].view(n, 1, 1), size[:, 0].view(n, 1, 1)); span_v = torch.where(ax == 1, size[:, 2].view(n, 1, 1), size[:, 1].view(n, 1, 1))
    for k in range(rects):
        on = torch.randint(0, 6, (n,), device=D, generator=g) if k else torch.full((n,), 2, device=D); on = on.view(n, 1, 1); has = U(g, 0, 1, n, 1, 1) < .6
        cu, cv, hu, hv = U(g, .05, .95, n, 1, 1) * span_u, U(g, .1, .9, n, 1, 1) * span_v, U(g, .15, 1.1, n, 1, 1), U(g, .15, 1., n, 1, 1)
        door = (U(g, 0, 1, n, 1, 1) < .3) & (on != 2) & (on != 3); cv = torch.where(door, torch.ones_like(cv), cv); hv = torch.where(door, torch.ones_like(hv) * 1.02, hv); hu = torch.where(door, hu.clamp(max=.5), hu)
        m = has & (face == on) & (on != 3) & ((pu - cu).abs() < hu) & ((pv - cv).abs() < hv); frame = m & (((pu - cu).abs() > hu - .06) | ((pv - cv).abs() > hv - .06))
        c = pattern(g, pu, pv, 1); lit = (U(g, 0, 1, n, 1, 1) < .35) & (on != 2); c = torch.where(lit[:, None], (c * .3 + .8).clamp(max=1.3), c); c = torch.where(frame[:, None], U(g, .1, 1., n, 3, 1, 1), c)
        img = torch.where(m[:, None], c, img); cls = torch.where(m, torch.where(on == 2, 5, 4), cls)
    # skirting board: a thin strip that separates wall and floor in real rooms (it belongs to the wall)
    sk = (cls == 1) & (P[:, 1] < U(g, 0, .14, n, 1, 1)); img = torch.where(sk[:, None], U(g, .2, 1, n, 3, 1, 1), img)
    ao = 1.
    for i in range(3):
        a = torch.minimum(P[:, i], size[:, i].view(n, 1, 1) - P[:, i]).clamp(min=0); ao = ao * torch.where(ax == i, torch.ones_like(a), 1 - .35 * torch.exp(-a / .25))
    # furniture: boxes standing on the floor (or hanging), turned about the vertical axis, and ellipsoids
    foot = torch.zeros_like(t)
    for k in range(boxes + 2):
        has = U(g, 0, 1, n, 1, 1) < .62; h = torch.stack([U(g, .08, 1., n), U(g, .04, .95, n) * torch.where(U(g, 0, 1, n) < .3, 1.3, .6), U(g, .08, .8, n)], 1)
        ctr = torch.stack([U(g, 0, 1, n) * size[:, 0], h[:, 1], cam[:, 2] + .9 + U(g, 0, 1, n) * (size[:, 2] - cam[:, 2])], 1)
        if k % 5 == 3: ctr[:, 1] = size[:, 1] * U(g, .5, 1, n)                                # shelves, cupboards, lamps
        if k % 5 == 4: h[:, 1] = .03; ctr[:, 1] = U(g, .4, .9, n)                             # table tops
        y = U(g, 0, 1.57, n) * (U(g, 0, 1, n) < .5); Ry = rot(-y, 0 * y, 0 * y)
        o = torch.einsum("nij,nj->ni", Ry, cam - ctr); q_ = torch.einsum("nij,njhw->nihw", Ry, r); q_ = torch.where(q_.abs() < 1e-6, torch.full_like(q_, 1e-6), q_)
        if k < boxes:
            t1, t2 = (-E(h) - E(o)) / q_, (E(h) - E(o)) / q_; en, a2 = torch.minimum(t1, t2).max(1); ex = torch.maximum(t1, t2).min(1)[0]; hit = (en < ex) & (en > .25)
            nn = -torch.zeros_like(r).scatter_(1, a2[:, None], torch.sign(torch.gather(q_, 1, a2[:, None])))
        else:
            q2, o2 = q_ / E(h), E(o) / E(h); A, B, C = (q2 ** 2).sum(1), (q2 * o2).sum(1), (o2 ** 2).sum(1) - 1; dsc = B * B - A * C
            en = (-B - dsc.clamp(min=0).sqrt()) / A; hit = (dsc > 0) & (en > .25); nn = (o2 + en[:, None] * q2) / E(h); nn = nn / nn.norm(dim=1, keepdim=True).clamp(min=1e-6); a2 = nn.abs().argmax(1)
        L = E(o) + en[:, None] * q_; c = pattern(g, torch.where(a2 == 0, L[:, 2], L[:, 0]), torch.where(a2 == 1, L[:, 2], L[:, 1]), 1)
        # soft contact shadow on whatever lies below the object
        G = torch.einsum("nij,njhw->nihw", Ry, P - E(ctr)); gap = torch.sqrt((G[:, 0].abs() - h[:, 0].view(n, 1, 1)).clamp(min=0) ** 2 + (G[:, 2].abs() - h[:, 2].view(n, 1, 1)).clamp(min=0) ** 2)
        foot = torch.maximum(foot, has * (face == 2) * .55 * torch.exp(-gap / .18))
        m = has & hit & (en < t); t = torch.where(m, en, t); cls = torch.where(m, 0, cls); img = torch.where(m[:, None], c, img)
        nor = torch.where(m[:, None], torch.einsum("nji,njhw->nihw", Ry, nn), nor); foot = torch.where(m, torch.zeros_like(foot), foot); ao = torch.where(m, torch.ones_like(t), ao)
    P = E(cam) + t[:, None] * r
    lum = U(g, .25, .7, n, 1, 1)                                                             # ambient light, then lamps
    for k in range(3):
        lp = torch.stack([U(g, .05, .95, n) * size[:, 0], U(g, .5, .98, n) * size[:, 1], U(g, .1, .95, n) * size[:, 2]], 1); l = E(lp) - P; dd = l.norm(dim=1).clamp(min=.2)
        lum = lum + U(g, 0, 1.6, n, 1, 1) * ((nor * l).sum(1) / dd).clamp(min=0) / (1 + dd ** 2 * .6)
    img = img * (lum * ao * (1 - foot))[:, None]
    # screen-space radial contours r(a) = r0 (1 + sum_k c_k cos(k a + p_k)), as in SegRCDB: plants, people, clutter
    for k in range(blobs):
        has = U(g, 0, 1, n, 1, 1) < .5; x, y = xx - U(g, -.5, .5, n, 1, 1), yy - U(g, -.5, .4, n, 1, 1); a = torch.atan2(y, x); rr = 1.
        for j in range(1, 7): rr = rr + U(g, 0, .5, n, 1, 1) / j * torch.cos(j * a + U(g, 0, 6.3, n, 1, 1))
        m = has & (torch.sqrt((x * U(g, .6, 1.8, n, 1, 1)) ** 2 + y ** 2) < U(g, .03, .16, n, 1, 1) * rr); img = torch.where(m[:, None], pattern(g, x * 4, y * 4, 1) * U(g, .4, 1.1, n, 1, 1, 1), img)
        cls = torch.where(m, 6, cls); t = torch.where(m, t * .5, t)
    img = img * U(g, .85, 1.15, n, 3, 1, 1) * U(g, .7, 1.3, n, 1, 1, 1); img = img.clamp(0, 1.) ** U(g, .6, 1.2, n, 1, 1, 1)
    img = img + U(g, 0, .04, n, 1, 1, 1) * torch.randn(img.shape, device=D, generator=g)
    return (img.clamp(0, 1) * 255), cls.long(), torch.einsum("nji,njhw->nihw", R, nor), 1 / t.clamp(min=.3)


if __name__ == "__main__":  # python rooms.py out.png : a sheet to look at
    import sys, time, cv2, numpy as np
    dev = "cuda" if torch.cuda.is_available() else "cpu"; g = torch.Generator(dev).manual_seed(3); t0 = time.time(); a, c, nrm, inv = make(16, 288, g)
    pal = torch.tensor([[60, 60, 60], [66, 135, 245], [245, 150, 40], [200, 240, 200], [200, 60, 200], [240, 230, 60], [120, 20, 20]], device=dev)[c].permute(0, 3, 1, 2)
    grid = lambda z: torch.cat([torch.cat(list(z[i:i + 8]), 2) for i in (0, 8)], 1); s = torch.cat([grid(a)[:, :288], grid(pal.float())[:, :288], grid(a)[:, 288:], grid(pal.float())[:, 288:]], 1)
    cv2.imwrite(sys.argv[1], cv2.resize(s.byte().permute(1, 2, 0).cpu().numpy()[..., ::-1], None, fx=.6, fy=.6)); print("first call s", time.time() - t0, "share", [round(float((c == k).float().mean()), 3) for k in range(7)])
    if dev == "cuda":
        t0 = time.time(); [make(16, 288, g) for _ in range(20)]; torch.cuda.synchronize(); print("img/s", 320 / (time.time() - t0), "MB", torch.cuda.max_memory_allocated() / 2**20)
