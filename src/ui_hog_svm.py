"""Partie de l'interface dediee au modele HOG + SVM (nouvelle fonctionnalite).

Regroupee dans un "mixin" pour ne pas melanger ce code avec l'interface
existante : la classe App de ui.py herite de HogSvmMixin.

Fonctionnalites :
  - mode de detection "Pieces : modele HOG + SVM (appris)"
  - bouton "Entrainer le modele" sur le dataset de pieces (pseudo-annotation + SVM)
  - bouton "Evaluer sur le test" : tableau comparatif HOG+SVM / Hough / AUTO
  - curseur du seuil de decision du SVM
"""

import os
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import cv2

from .ml.hog_svm import MODELE_DEFAUT, CompteurHogSvm

DOSSIER_RESULTATS = os.path.join(os.path.dirname(MODELE_DEFAUT), os.pardir, "resultats_hog_svm")
DOSSIER_RESULTATS = os.path.abspath(DOSSIER_RESULTATS)


class HogSvmMixin:
    _modele_hog = None
    _hog_en_cours = False

    # ------------------------------------------------------------ section UI
    def _construire_section_hog_svm(self, left):
        tk.Frame(left, bg="#e2e8f0", height=1).pack(fill=tk.X, pady=10)
        tk.Label(left, text="Modele HOG + SVM (pieces)", font=("Segoe UI", 10, "bold"),
                 bg="white", fg="#0f172a").pack(anchor="w")
        tk.Label(left, text="Apprentissage sur le dataset de pieces :\n"
                            "candidats Hough -> HOG -> SVM lineaire -> comptage",
                 font=("Segoe UI", 8), bg="white", fg="#64748b", justify=tk.LEFT).pack(anchor="w")

        self.btn_hog_train = tk.Button(left, text="Entrainer le modele HOG + SVM",
                                       command=self._entrainer_hog_svm,
                                       bg="#be185d", fg="white", font=("Segoe UI", 9, "bold"),
                                       relief=tk.FLAT, padx=10, pady=6, cursor="hand2",
                                       activebackground="#9d174d")
        self.btn_hog_train.pack(fill=tk.X, pady=(6, 2))
        self.btn_hog_eval = tk.Button(left, text="Evaluer sur le test (comparaison)",
                                      command=self._evaluer_hog_svm,
                                      bg="#9d174d", fg="white", font=("Segoe UI", 9, "bold"),
                                      relief=tk.FLAT, padx=10, pady=6, cursor="hand2",
                                      activebackground="#831843")
        self.btn_hog_eval.pack(fill=tk.X, pady=2)
        self.var_hog_auto = tk.BooleanVar(value=False)
        tk.Checkbutton(left, text="Inclure AUTO dans la comparaison (plus lent)",
                       variable=self.var_hog_auto, bg="white",
                       font=("Segoe UI", 8)).pack(anchor="w")

        tk.Label(left, text="Seuil de decision SVM (haut = plus strict)",
                 font=("Segoe UI", 9, "bold"), bg="white", fg="#334155").pack(anchor="w", pady=(6, 0))
        self.slider_hog_seuil = tk.Scale(left, from_=-2.0, to=3.0, resolution=0.1,
                                         orient=tk.HORIZONTAL, bg="white",
                                         highlightthickness=0, length=290)
        self.slider_hog_seuil.set(0.0)
        self.slider_hog_seuil.pack(fill=tk.X)

        self.lbl_hog = tk.Label(left, text="", font=("Segoe UI", 8), bg="white",
                                fg="#64748b", wraplength=290, justify=tk.LEFT)
        self.lbl_hog.pack(anchor="w", pady=(0, 4))
        self._charger_modele_hog(silencieux=True)

    # ------------------------------------------------------------- modele
    def _charger_modele_hog(self, silencieux=False):
        if not os.path.isfile(MODELE_DEFAUT):
            self._modele_hog = None
            self.lbl_hog.config(text="Aucun modele entraine.\nCliquez sur 'Entrainer'.", fg="#b45309")
            return None
        try:
            self._modele_hog = CompteurHogSvm.charger(MODELE_DEFAUT)
        except Exception as e:
            self._modele_hog = None
            if not silencieux:
                messagebox.showerror("HOG + SVM", f"Modele illisible :\n{e}")
            return None
        inf = self._modele_hog.infos
        self.slider_hog_seuil.set(round(self._modele_hog.seuil, 1))
        self.lbl_hog.config(
            text=(f"Modele charge : C={inf.get('C')}, seuil={self._modele_hog.seuil:+.1f}\n"
                  f"{inf.get('n_images_train_acceptees', '?')} images / "
                  f"{inf.get('n_exemples', '?')} exemples HOG ({inf.get('dim_hog', '?')} dim.)\n"
                  f"MAE validation = {inf.get('mae_val', float('nan')):.2f} piece(s)"
                  + ("\n2e passe taille : actives" if self._modele_hog.passe2[0] > 0 else "")),
            fg="#15803d")
        return self._modele_hog

    def _modele_ou_erreur(self):
        if self._modele_hog is None and self._charger_modele_hog() is None:
            messagebox.showinfo("HOG + SVM",
                                "Aucun modele HOG + SVM.\n"
                                "Cliquez d'abord sur 'Entrainer le modele HOG + SVM'.")
            return None
        return self._modele_hog

    # ----------------------------------------------------------- pipeline
    def pipeline_hog_svm(self, bgr):
        modele = self._modele_ou_erreur()
        if modele is None:
            raise RuntimeError("modele HOG + SVM non entraine")
        seuil = float(self.slider_hog_seuil.get())
        r = modele.detecter(bgr, seuil=seuil)

        # image 3 : decision du SVM sur chaque candidat (vert = piece, rouge = rejete)
        vue_svm = bgr.copy()
        cercles, scores = r["tous_cercles"], r["tous_scores"]
        for (x, y, rr), s in sorted(zip(cercles, scores), key=lambda t: t[1]):
            coul = (0, 200, 0) if s >= seuil else (0, 0, 220)
            cv2.circle(vue_svm, (int(x), int(y)), int(rr), coul, 2 if s >= seuil else 1)

        self.lbl_params.config(
            text=f"HOG + SVM : {r['n_candidats']} candidats Hough -> "
                 f"{int((scores >= seuil).sum())} acceptes par le SVM -> {r['n_passe1']} piece(s) apres NMS"
                 f" + {r['n'] - r['n_passe1']} par coherence de taille = {r['n']}\n"
                 f"seuil SVM = {seuil:+.1f}  (resultat : vert = SVM, bleu = 2e passe)")
        # image 2 : ce que "voit" le modele -> les gradients orientes (HOG)
        from .ml.features import image_hog, gris_de
        img2 = image_hog(gris_de(bgr))
        img3 = cv2.cvtColor(vue_svm, cv2.COLOR_BGR2RGB)
        return img2, img3, r["finale_brute"], r["n"], r["objets"]

    # ------------------------------------------------------- entrainement
    def _hog_boutons(self, actif):
        etat = tk.NORMAL if actif else tk.DISABLED
        self.btn_hog_train.config(state=etat)
        self.btn_hog_eval.config(state=etat)

    def _entrainer_hog_svm(self):
        if self._hog_en_cours:
            return
        from .ml.dataset import CSV_DEFAUT
        if not os.path.isfile(CSV_DEFAUT):
            messagebox.showerror("HOG + SVM", f"Dataset introuvable :\n{CSV_DEFAUT}")
            return
        if not messagebox.askyesno(
                "Entrainer HOG + SVM",
                "L'entrainement analyse tout le dataset de pieces (1444 images).\n"
                "La premiere fois cela peut prendre 10 a 20 minutes\n"
                "(les candidats sont ensuite gardes en cache).\n\nContinuer ?"):
            return
        self._hog_en_cours = True
        self._hog_boutons(False)
        self.lbl_hog.config(text="Entrainement en cours ...", fg="#be185d")

        def log(msg):
            self.root.after(0, lambda m=msg: self.lbl_hog.config(text=m, fg="#be185d"))

        def progress(i, n):
            if i % 10 == 0 or i == n:
                log(f"Pseudo-annotation : image {i}/{n}")

        def travail():
            try:
                from .ml.dataset import lire_dataset, decouper_train_val_test
                from .ml.hog_svm import entrainer
                train, val, _test = decouper_train_val_test(lire_dataset())
                modele, rapport = entrainer(train, val, log=log, progress=progress)
                modele.sauver(MODELE_DEFAUT)
                self.root.after(0, lambda: self._hog_entraine(rapport))
            except Exception as e:
                self.root.after(0, lambda err=str(e): self._hog_erreur(err))

        threading.Thread(target=travail, daemon=True).start()

    def _hog_entraine(self, rapport):
        self._hog_en_cours = False
        self._hog_boutons(True)
        self._charger_modele_hog()
        pv = rapport["patchs_val"]
        messagebox.showinfo(
            "HOG + SVM entraine",
            f"Modele enregistre : models/hog_svm_coins.joblib\n\n"
            f"Exemples : {rapport['n_positifs']} positifs, {rapport['n_negatifs']} negatifs\n"
            f"Classification des patchs (validation) :\n"
            f"  precision {pv['precision']:.2f}  rappel {pv['recall']:.2f}  F1 {pv['f1']:.2f}\n"
            f"Comptage (validation) : MAE = {rapport['mae_val']:.2f} piece(s)\n"
            f"C = {rapport['C']}, seuil = {rapport['seuil']:+.1f}")

    def _hog_erreur(self, msg):
        self._hog_en_cours = False
        self._hog_boutons(True)
        self.lbl_hog.config(text=f"Erreur : {msg}", fg="#b42318")
        messagebox.showerror("HOG + SVM", msg)

    # ---------------------------------------------------------- evaluation
    def _evaluer_hog_svm(self):
        if self._hog_en_cours:
            return
        modele = self._modele_ou_erreur()
        if modele is None:
            return
        modele.seuil = float(self.slider_hog_seuil.get())
        self._hog_en_cours = True
        self._hog_boutons(False)
        avec_auto = bool(self.var_hog_auto.get())

        def progress(i, n):
            if i % 5 == 0 or i == n:
                self.root.after(0, lambda: self.lbl_hog.config(
                    text=f"Evaluation : image {i}/{n}", fg="#be185d"))

        def travail():
            try:
                from .ml.dataset import lire_dataset, decouper_train_val_test
                from .ml.evaluate import evaluer, sauver_resultats
                _tr, _va, test = decouper_train_val_test(lire_dataset())
                resume, preds = evaluer(modele, test, avec_auto=avec_auto,
                                        log=lambda m: None, progress=progress)
                sauver_resultats(resume, preds, modele.infos, DOSSIER_RESULTATS)
                self.root.after(0, lambda: self._hog_evalue(resume))
            except Exception as e:
                self.root.after(0, lambda err=str(e): self._hog_erreur(err))

        threading.Thread(target=travail, daemon=True).start()

    def _hog_evalue(self, resume):
        self._hog_en_cours = False
        self._hog_boutons(True)
        self._charger_modele_hog()
        win = tk.Toplevel(self.root)
        win.title("Evaluation du comptage sur l'ensemble de test")
        win.configure(bg="white")
        n_img = next(iter(resume.values()))["global_"]["n_images"]
        tk.Label(win, text=f"Comptage sur {n_img} images de test jamais vues pendant l'entrainement",
                 bg="white", font=("Segoe UI", 11, "bold"), fg="#0f172a").pack(pady=(10, 4))

        # taille adaptee a l'ecran (barre des taches comprise)
        larg = min(1000, win.winfo_screenwidth() - 80)
        haut = min(780, win.winfo_screenheight() - 140)
        win.geometry(f"{larg}x{haut}+40+20")
        cadre = tk.Frame(win, bg="white")
        cadre.pack(fill=tk.X, padx=10)
        cols = ("methode", "dossier", "mae", "rmse", "exact", "pres1")
        tree = ttk.Treeview(cadre, columns=cols, show="headings", height=9)
        barre = ttk.Scrollbar(cadre, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=barre.set)
        barre.pack(side=tk.RIGHT, fill=tk.Y)
        for c, t, w in [("methode", "Methode", 140), ("dossier", "Pays", 110),
                        ("mae", "MAE", 70), ("rmse", "RMSE", 70),
                        ("exact", "% exact", 80), ("pres1", "% a +-1", 80)]:
            tree.heading(c, text=t)
            tree.column(c, width=w, anchor="center")
        tree.pack(side=tk.LEFT, fill=tk.X, expand=True)
        for m, d in resume.items():
            g = d["global_"]
            tree.insert("", "end", values=(m, "TOUT", g["mae"], g["rmse"],
                                           g["exact_pct"], g["a_un_pres_pct"]))
        for m, d in resume.items():
            for pays, g in d["par_dossier"].items():
                tree.insert("", "end", values=(m, pays.replace("_coins", ""), g["mae"], g["rmse"],
                                               g["exact_pct"], g["a_un_pres_pct"]))

        tk.Label(win, text=f"Fichiers detailles : {DOSSIER_RESULTATS}",
                 bg="white", fg="#64748b", font=("Segoe UI", 8)).pack(side=tk.BOTTOM, pady=(0, 8))

        # Graphique dessine directement par matplotlib : s'adapte a la fenetre
        # et a la mise a l'echelle d'affichage de Windows (125 %, 150 %...)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from .ml.evaluate import figure_comparaison
        fig = figure_comparaison(resume)
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=8)
        canvas.draw()
