"""Mini-projet OpenCV : analyser un objet colore dans une video.

Le pipeline est volontairement separe en fonctions :
video -> HSV -> masque -> morphologie -> contours -> mesures -> annotations.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2 as cv
import matplotlib

# Le graphique final est enregistre dans un fichier, sans ouvrir de fenetre Tk.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Reglages adaptes a IMG_3202.MP4 : le haut rouge du personnage central.
LOWER_HSV = np.array([165, 90, 35])
UPPER_HSV = np.array([180, 255, 180])
MIN_AREA = 900
KERNEL = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))


def ouvrir_source(source: str) -> cv.VideoCapture:
    """Ouvre un fichier video ou une webcam ("0" pour la premiere webcam)."""
    source_value: int | str = int(source) if source.isdigit() else source
    cap = cv.VideoCapture(source_value)
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la source : {source}")
    return cap


def creer_masque(frame: np.ndarray) -> np.ndarray:
    """Isole les pixels rouges puis retire le bruit et comble de petits trous."""
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, LOWER_HSV, UPPER_HSV)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, KERNEL, iterations=1)
    return cv.morphologyEx(mask, cv.MORPH_CLOSE, KERNEL, iterations=2)


def mesurer_objets(mask: np.ndarray, min_area: float) -> list[dict[str, float | int]]:
    """Transforme les regions blanches du masque en mesures geometriques."""
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    objets: list[dict[str, float | int]] = []

    for contour in contours:
        area = cv.contourArea(contour)
        if area < min_area:
            continue

        x, y, w, h = cv.boundingRect(contour)
        moments = cv.moments(contour)
        if moments["m00"] == 0:
            continue

        objets.append(
            {
                "area": round(float(area), 2),
                "cx": int(moments["m10"] / moments["m00"]),
                "cy": int(moments["m01"] / moments["m00"]),
                "x": x,
                "y": y,
                "w": w,
                "h": h,
            }
        )

    # Le plus grand contour est considere comme l'objet principal.
    return sorted(objets, key=lambda objet: float(objet["area"]), reverse=True)


def annoter_frame(frame: np.ndarray, objets: list[dict[str, float | int]], index: int) -> np.ndarray:
    """Dessine les boites, centres et mesures sur une copie de la frame."""
    resultat = frame.copy()
    cv.putText(
        resultat,
        f"Frame : {index} | objets detectes : {len(objets)}",
        (15, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv.LINE_AA,
    )

    for numero, objet in enumerate(objets, start=1):
        x, y, w, h = (int(objet[cle]) for cle in ("x", "y", "w", "h"))
        cx, cy = int(objet["cx"]), int(objet["cy"])
        area = float(objet["area"])
        cv.rectangle(resultat, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv.circle(resultat, (cx, cy), 5, (0, 0, 255), -1)
        cv.putText(
            resultat,
            f"Objet {numero} | aire={area:.0f}px2 | centre=({cx}, {cy})",
            (x, max(25, y - 10)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
            cv.LINE_AA,
        )
    return resultat


def sauvegarder_csv(mesures: list[dict[str, float | int]], chemin: Path) -> None:
    champs = ["frame", "temps_s", "objet", "area", "cx", "cy", "x", "y", "w", "h"]
    with chemin.open("w", newline="", encoding="utf-8") as fichier:
        writer = csv.DictWriter(fichier, fieldnames=champs)
        writer.writeheader()
        writer.writerows(mesures)


def tracer_statistiques(mesures: list[dict[str, float | int]], chemin: Path) -> None:
    """Cree une figure finale : aire et position du plus grand objet par frame."""
    if not mesures:
        return

    principales: dict[int, dict[str, float | int]] = {}
    for mesure in mesures:
        frame = int(mesure["frame"])
        if frame not in principales or float(mesure["area"]) > float(principales[frame]["area"]):
            principales[frame] = mesure

    frames = sorted(principales)
    aires = [float(principales[frame]["area"]) for frame in frames]
    positions_x = [int(principales[frame]["cx"]) for frame in frames]
    positions_y = [int(principales[frame]["cy"]) for frame in frames]

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(frames, aires, color="tab:orange")
    axes[0].set_title("Aire de l'objet principal")
    axes[0].set_ylabel("Aire (pixels²)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(frames, positions_x, label="centre x", color="tab:blue")
    axes[1].plot(frames, positions_y, label="centre y", color="tab:red")
    axes[1].set_title("Position du centre de l'objet principal")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("Position (pixels)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(chemin, dpi=160)
    plt.close(fig)


def analyser_video(source: str, dossier_sortie: Path, afficher: bool, min_area: float) -> None:
    dossier_sortie.mkdir(parents=True, exist_ok=True)
    cap = ouvrir_source(source)

    fps = cap.get(cv.CAP_PROP_FPS) or 25.0
    largeur = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    hauteur = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    writer = cv.VideoWriter(str(dossier_sortie / "video_annotee.mp4"), fourcc, fps, (largeur, hauteur))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Impossible de creer la video de sortie.")

    mesures: list[dict[str, float | int]] = []
    frame_index = 0
    delai = max(1, int(1000 / fps))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            mask = creer_masque(frame)
            objets = mesurer_objets(mask, min_area)
            annotee = annoter_frame(frame, objets, frame_index)
            writer.write(annotee)

            for numero, objet in enumerate(objets, start=1):
                mesures.append(
                    {
                        "frame": frame_index,
                        "temps_s": round(frame_index / fps, 3),
                        "objet": numero,
                        **objet,
                    }
                )

            if afficher:
                cv.imshow("Analyse d'objet - video annotee", annotee)
                cv.imshow("Masque binaire", mask)
                if cv.waitKey(delai) & 0xFF == ord("q"):
                    break
            frame_index += 1
    finally:
        cap.release()
        writer.release()
        cv.destroyAllWindows()

    sauvegarder_csv(mesures, dossier_sortie / "mesures.csv")
    tracer_statistiques(mesures, dossier_sortie / "statistiques.png")
    print(f"Analyse terminee : {frame_index} frames traitees.")
    print(f"Resultats enregistres dans : {dossier_sortie.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse un objet colore dans une video.")
    parser.add_argument("source", help="Chemin de la video ou 0 pour la webcam.")
    parser.add_argument("--output", default="resultats", help="Dossier de sortie.")
    parser.add_argument("--min-area", type=float, default=MIN_AREA, help="Aire minimale d'un objet.")
    parser.add_argument("--no-display", action="store_true", help="N'affiche pas les fenetres OpenCV.")
    args = parser.parse_args()
    analyser_video(args.source, Path(args.output), not args.no_display, args.min_area)


if __name__ == "__main__":
    main()
