"""Đổi quần ôm thành quần ống rộng suông (giữ màu trắng) bằng cách giãn ngang phần quần theo từng hàng."""
import sys, cv2, numpy as np
src, dst = sys.argv[1], sys.argv[2]
im = cv2.imread(src); H, W = im.shape[:2]
X0, X1, Y0 = 1380, 1760, 1400          # vùng chứa quần
roi = im[:, X0:X1]
hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
m = ((hsv[..., 2] > 150) & (hsv[..., 1] < 60)).astype(np.uint8)
m[:Y0] = 0
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(m)
k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); m = (lab == k)
ys = np.where(m.any(1))[0]; y0, y1 = ys.min(), ys.max()
L = np.zeros(H); R = np.zeros(H)
for y in range(y0, y1 + 1):
    xs = np.where(m[y])[0]
    if len(xs): L[y], R[y] = xs.min(), xs.max()
for a in (L, R):
    a[y0:y1+1] = cv2.GaussianBlur(a[y0:y1+1].reshape(-1,1).astype(np.float32),(1,0),sigmaX=0,sigmaY=15).ravel()
# vùng thân quần bắt đầu sau gấu áo vest
ystart = y0 + 130
mapx = np.tile(np.arange(X1 - X0, dtype=np.float32), (H, 1)); mapy = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, X1 - X0))
out = im.copy()
for y in range(ystart, y1 + 1):
    t = (y - ystart) / max(1, y1 - ystart); s = t ** 1.3
    nl = L[y] - 45 * s; nr = R[y] + 60 * s
    xs = np.arange(X1 - X0)
    inside = (xs >= nl) & (xs <= nr)
    sx = L[y] + (xs - nl) / (nr - nl) * (R[y] - L[y])
    mapx[y] = np.where(inside, sx, xs)
warp = cv2.remap(roi, mapx, mapy, cv2.INTER_CUBIC)
# mặt nạ mới, làm mềm mép
nm = np.zeros((H, X1 - X0), np.float32)
for y in range(ystart, y1 + 1):
    t = (y - ystart) / max(1, y1 - ystart); s = t ** 1.3
    nm[y, int(max(0, L[y] - 45 * s)):int(min(X1 - X0, R[y] + 60 * s))] = 1
# phần trên (trước ystart) giữ nguyên
nm[:ystart] = m[:ystart]
nm = cv2.GaussianBlur(nm, (0, 0), 2)[..., None]
res = (warp * nm + roi * (1 - nm)).astype(np.float32)
# nếp vải dọc giữa hai ống quần
for y in range(ystart + 60, y1 + 1):
    c = int(L[y] + (R[y]-L[y])*0.55 + 8*(y-ystart)/(y1-ystart)); a = (y-ystart)/(y1-ystart)
    x = np.arange(X1-X0); res[y] *= (1 - 0.10*a*np.exp(-((x-c)/6.0)**2))[:, None]
out[:, X0:X1] = np.clip(res,0,255).astype(np.uint8)
cv2.imwrite(dst, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
print("ok", y0, y1)
