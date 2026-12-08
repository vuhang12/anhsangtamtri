"""Thay quần ôm bằng quần ống rộng suông chất lụa trắng: dựng lại ống quần bằng nếp vải + ánh lụa."""
import sys, cv2, numpy as np
src, dst = sys.argv[1], sys.argv[2]
im = cv2.imread(src); H, W = im.shape[:2]
X0, X1, Y0 = 1300, 1900, 1400
roi = im[:, X0:X1].copy(); w = X1 - X0
hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
m = ((hsv[..., 2] > 150) & (hsv[..., 1] < 60)).astype(np.uint8); m[:Y0] = 0
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(m)
m = lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
ys = np.where(m.any(1))[0]; y0, y1 = ys.min(), ys.max()
L = np.full(H, np.nan); R = np.full(H, np.nan)
for y in range(y0, y1 + 1):
    xs = np.where(m[y])[0]
    if len(xs): L[y], R[y] = xs.min(), xs.max()
ys0 = y0 + 6                                  # ngay dưới gấu áo vest
HL, HR = L[ys0], R[ys0]
yy = np.arange(H, dtype=np.float32)[:, None]; xx = np.arange(w, dtype=np.float32)[None, :]
t = np.clip((yy - ys0) / (y1 - ys0), 0, 1)
# viền ngoài: rộng từ hông, đổ thẳng, loe nhẹ + gợn sóng mềm của lụa
wob = 6 * np.sin(yy / 55.0)
nl = HL - 4 - 60 * t ** 0.9 + wob
nr = HR + 6 + 70 * t ** 0.9 - wob
nl = np.minimum(nl, np.nan_to_num(L, nan=1e9)[:, None] - 8); nr = np.maximum(nr, np.nan_to_num(R, nan=-1e9)[:, None] + 8)
mask = ((xx >= nl) & (xx <= nr) & (yy >= ys0)).astype(np.float32)
mask[:ys0] = 0
mask *= np.clip((yy - ys0) / 28.0, 0, 1)   # mép trên mờ dần vào gấu áo
# phủ cả vùng quần cũ phía trên ys0 giữ nguyên (đã nằm trong áo/hông)
# --- tô lụa ---
u = (xx - nl) / np.maximum(nr - nl, 1)          # 0..1 ngang ống quần
base = np.array([236, 238, 240], np.float32)    # BGR trắng ngà
fold = (0.5 * np.sin(2 * np.pi * (u * 3.2 + 0.15 * t + 0.1 * np.sin(yy / 90.0)))
      + 0.3 * np.sin(2 * np.pi * (u * 6.1 - 0.2 * t) + 1.3)) * (0.35 + 0.65 * t)
shade = 1 + 0.075 * fold
shade *= 1 - 0.20 * (np.abs(u - 0.5) * 2) ** 3              # tối dần ra mép cho có khối
gap = np.exp(-((u - 0.52) / 0.012) ** 2) * np.clip((t - 0.05) * 3, 0, 1)
shade *= 1 - 0.22 * gap                                      # khe giữa hai ống
sheen = np.exp(-((u - 0.30 - 0.05 * np.sin(yy / 120)) / 0.05) ** 2) * 0.05 + np.exp(-((u - 0.72) / 0.04) ** 2) * 0.035
shade += sheen
silk = np.clip(base[None, None] * shade[..., None], 0, 255)
a = cv2.GaussianBlur(mask, (0, 0), 1.6)[..., None]
out = roi.astype(np.float32) * (1 - a) + silk * a
# bóng đổ nhẹ ở gần mép để tách khỏi nền
im[:, X0:X1] = np.clip(out, 0, 255).astype(np.uint8)
cv2.imwrite(dst, im, [cv2.IMWRITE_JPEG_QUALITY, 95]); print("ok", y0, y1)
