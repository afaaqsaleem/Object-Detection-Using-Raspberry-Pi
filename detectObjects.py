import cv2
import numpy as np


# ==================================================
# MORPHOLOGICAL CLOSING
# ==================================================


def apply_closing(edges, ksize=(7, 7)):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, ksize)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

# ==================================================
# EDGE FUSION
# ==================================================


def fuse_edges(edges):
    out = edges[0]
    for e in edges[1:]:
        out = cv2.bitwise_or(out, e)
    return out

# ==================================================
# PIPELINES
# ==================================================


def grayscale_pipeline(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 10, 250)
    return apply_closing(edges)


def rgb_pipeline(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    R, G, B = cv2.split(rgb)
    blurR = cv2.GaussianBlur(R, (3, 3), 0)
    blurG = cv2.GaussianBlur(G, (3, 3), 0)
    blurB = cv2.GaussianBlur(B, (3, 3), 0)
    edges = fuse_edges([
        cv2.Canny(blurR, 10, 250),
        cv2.Canny(blurG, 10, 250),
        cv2.Canny(blurB, 10, 250)
    ])
    return apply_closing(edges)


def luv_pipeline(img):
    luv = cv2.cvtColor(img, cv2.COLOR_BGR2LUV)
    L, U, V = cv2.split(luv)
    blurL = cv2.GaussianBlur(L, (3, 3), 0)
    blurU = cv2.GaussianBlur(U, (3, 3), 0)
    blurV = cv2.GaussianBlur(V, (3, 3), 0)
    edges = fuse_edges([
        cv2.Canny(blurL, 10, 250),
        cv2.Canny(blurU, 10, 250),
        cv2.Canny(blurV, 10, 250)
    ])
    return apply_closing(edges)

# ==================================================
# DETECTION + SHAPE LABELING
# ==================================================


def detect_and_label(edges, img, min_area=100):
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    out = img.copy()
    tri = rect = poly = 0

    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue

        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        v = len(approx)

        if v == 3:
            label = "Triangle"
            tri += 1
        elif v == 4:
            label = "Rectangle"
            rect += 1
        elif v > 4:
            label = "Polygon"
            poly += 1
        else:
            continue

        cv2.drawContours(out, [approx], -1, (0, 255, 0), 2)
        x, y = approx[0][0]
        cv2.putText(out, label, (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    return out, tri, rect, poly, tri + rect + poly

# ==================================================
# ADD TITLE ON IMAGE
# ==================================================


def add_title(img, text):
    cv2.putText(img, text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (220, 220, 220), 2)
    return img


def add_padding(img, pad=20, color=(211, 211, 211)):
    return cv2.copyMakeBorder(
        img,
        pad, pad, pad, pad,          # top, bottom, left, right
        cv2.BORDER_CONSTANT,
        value=color
    )


# ==================================================
# MAIN
# ==================================================
# <-- replace with your image
image = cv2.imread("images/undrObservation/Bline18.jpg")
if image is None:
    print("Error: Image not found")
    exit()


# --- Run pipelines ---
g_edges = grayscale_pipeline(image)
r_edges = rgb_pipeline(image)
l_edges = luv_pipeline(image)

out_g, tg, rg, pg, total_g = detect_and_label(g_edges, image)
out_r, tr, rr, pr, total_r = detect_and_label(r_edges, image)
out_l, tl, rl, pl, total_l = detect_and_label(l_edges, image)

# --- Titles ---
orig = add_title(image.copy(), "Original Image")
out_g = add_title(out_g, "Grayscale Detection")
out_r = add_title(out_r, "RGB Detection")
out_l = add_title(out_l, "LUV Detection")

orig = add_padding(orig)
out_g = add_padding(out_g)
out_r = add_padding(out_r)
out_l = add_padding(out_l)

combined = np.hstack([
    orig,
    out_g,
    out_r,
    out_l
])

# Create resizable window
cv2.namedWindow("Object Detection Comparison", cv2.WINDOW_NORMAL)


# screen_w, screen_h = get_screen_resolution()
screen_w, screen_h = 1024, 600
cv2.resizeWindow(
    "Object Detection Comparison",
    min(screen_w, combined.shape[1]),
    min(screen_h, combined.shape[0])
)

cv2.imshow("Object Detection Comparison", combined)

# ==================================================
# RESULTS TABLE (TERMINAL)
# ==================================================
print("\n================= RESULTS TABLE =================")
print("{:<15} {:<10} {:<12} {:<12} {:<10}".format(
    "Method", "Triangles", "Rectangles", "Polygons", "Total"
))
print("-" * 65)
print("{:<15} {:<10} {:<12} {:<12} {:<10}".format(
    "Grayscale", tg, rg, pg, total_g
))
print("{:<15} {:<10} {:<12} {:<12} {:<10}".format(
    "RGB", tr, rr, pr, total_r
))
print("{:<15} {:<10} {:<12} {:<12} {:<10}".format(
    "LUV", tl, rl, pl, total_l
))

cv2.waitKey(0)
cv2.destroyAllWindows()
