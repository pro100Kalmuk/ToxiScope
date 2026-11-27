import argparse
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import logging
import numpy as np
from analyser import Analyser
from report_export import ReportExporter
from ui_components import AnimatedLoader

APP_DIR = os.path.dirname(os.path.abspath(__file__))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(APP_DIR, 'toxic_analyzer.log'), encoding='utf-8'),
        logging.StreamHandler()
    ]
)


class ToxicAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ToxiSProject — текстовый анализатор")
        self.root.geometry("1200x700")
        self.root.minsize(800, 500)

        self.is_processing = False
        self.confidence_threshold = 0.5
        self.analyser = Analyser(os.path.join(APP_DIR, 'model'))

        self.current_theme = 'light'
        self.setup_styles()
        self.setup_ui()
        self.apply_theme()

        # Для навигации по найденным сообщениям
        self.match_indices = []
        self.current_match = -1
        self.message_positions = {}

        logging.info("Приложение запущено (расширенные классы, тональность, темы)")

    def setup_styles(self):
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.light_colors = {
            'bg': '#f0f0f0',
            'left_bg': '#e8e8e8',
            'frame_bg': '#e8e8e8',
            'text_bg': '#fefefe',
            'text_fg': '#2c3e50',
            'button_bg': '#3498db',
            'button_fg': 'white',
            'entry_bg': 'white',
            'entry_fg': 'black',
            'canvas_bg': 'white',
            'status_bg': '#d5d5d5'
        }
        self.dark_colors = {
            'bg': '#2d2d2d',
            'left_bg': '#3c3f41',
            'frame_bg': '#3c3f41',
            'text_bg': '#1e1e1e',
            'text_fg': '#d4d4d4',
            'button_bg': '#0e639c',
            'button_fg': 'white',
            'entry_bg': '#3c3f41',
            'entry_fg': '#d4d4d4',
            'canvas_bg': '#252526',
            'status_bg': '#2d2d2d'
        }

    def apply_theme(self):
        colors = self.light_colors if self.current_theme == 'light' else self.dark_colors
        self.root.configure(bg=colors['bg'])
        self.left_frame.configure(bg=colors['left_bg'])
        for child in self.left_frame.winfo_children():
            self._recursive_theme(child, colors)
        self.text_widget.configure(bg=colors['text_bg'], fg=colors['text_fg'])
        self.right_frame.configure(bg=colors['bg'])
        self.text_container.configure(bg=colors['bg'])
        self.bottom_frame.configure(bg=colors['status_bg'])
        self.progress_label.configure(bg=colors['status_bg'], fg=colors['text_fg'])
        self.browse_button.configure(bg=colors['button_bg'], fg=colors['button_fg'])
        self.load_button.configure(bg=colors['button_bg'], fg=colors['button_fg'])
        self.analys_button.configure(bg='#f39c12', fg='white')
        self.stats_button.configure(bg='#9b59b6', fg='white')
        self.detailed_stats_button.configure(bg='#1abc9c', fg='white')
        self.export_button.configure(bg='#e67e22', fg='white')
        self.theme_btn.configure(bg='#607d8b', fg='white')
        self.prev_btn.configure(bg='#3498db', fg='white')
        self.next_btn.configure(bg='#3498db', fg='white')
        self.path_entry.configure(bg=colors['entry_bg'], fg=colors['entry_fg'], insertbackground=colors['entry_fg'])
        self.combobox.configure(style='TCombobox')
        self.style.configure('TCombobox', fieldbackground=colors['entry_bg'], foreground=colors['entry_fg'])
        for frame in [self.load_frame, self.thresh_frame, self.search_frame, self.action_frame]:
            frame.configure(bg=colors['frame_bg'], fg=colors['text_fg'])
            for lbl in frame.winfo_children():
                if isinstance(lbl, (tk.Label, tk.LabelFrame)):
                    lbl.configure(bg=colors['frame_bg'], fg=colors['text_fg'])
        self.match_counter_label.configure(bg=colors['status_bg'], fg=colors['text_fg'])

        if self.current_theme == 'light':
            self.text_widget.tag_configure("highlight", background="yellow", foreground="black")
            self.text_widget.tag_configure("toxic", background="#ffcccc", foreground="black")
            self.text_widget.tag_configure("author", foreground="#2980b9", font=('Segoe UI', 10, 'bold'))
            self.text_widget.tag_configure("positive_bg", background="#d4f1d4")
            self.text_widget.tag_configure("negative_bg", background="#f4d4d4")
            self.text_widget.tag_configure("neutral_bg", background="#e8e8e8")
            self.text_widget.tag_configure("positive", foreground="green")
            self.text_widget.tag_configure("negative", foreground="red")
            self.text_widget.tag_configure("neutral", foreground="gray")
        else:
            self.text_widget.tag_configure("highlight", background="#004c99", foreground="white")
            self.text_widget.tag_configure("toxic", background="#8b0000", foreground="white")
            self.text_widget.tag_configure("author", foreground="#66ccff", font=('Segoe UI', 10, 'bold'))
            self.text_widget.tag_configure("positive_bg", background="#1e3a1e")
            self.text_widget.tag_configure("negative_bg", background="#3a1e1e")
            self.text_widget.tag_configure("neutral_bg", background="#2d2d2d")
            self.text_widget.tag_configure("positive", foreground="lightgreen")
            self.text_widget.tag_configure("negative", foreground="lightcoral")
            self.text_widget.tag_configure("neutral", foreground="lightgray")
        self.text_widget.tag_configure("bold", font=('Segoe UI', 10, 'bold'))

    def _recursive_theme(self, widget, colors):
        try:
            if isinstance(widget, (tk.Frame, tk.LabelFrame)):
                widget.configure(bg=colors['frame_bg'])
            elif isinstance(widget, tk.Label):
                widget.configure(bg=colors['frame_bg'], fg=colors['text_fg'])
            elif isinstance(widget, tk.Button):
                if widget.cget('bg') not in ('#f39c12', '#9b59b6', '#1abc9c', '#e67e22', '#607d8b', '#3498db'):
                    widget.configure(bg=colors['button_bg'], fg=colors['button_fg'])
        except:
            pass
        for child in widget.winfo_children():
            self._recursive_theme(child, colors)

    def toggle_theme(self):
        self.current_theme = 'dark' if self.current_theme == 'light' else 'light'
        self.apply_theme()
        logging.info(f"Тема переключена на {self.current_theme}")

    def setup_ui(self):
        main_paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, sashrelief=tk.RAISED, sashwidth=6)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.left_frame = tk.Frame(main_paned, width=280, relief=tk.FLAT, bd=0)
        main_paned.add(self.left_frame, width=280, minsize=240)

        tk.Label(self.left_frame, text="📋 Управление анализом", font=('Segoe UI', 12, 'bold')).pack(pady=(10, 5), padx=10, anchor='w')
        ttk.Separator(self.left_frame, orient='horizontal').pack(fill='x', padx=10, pady=5)

        self.theme_btn = tk.Button(self.left_frame, text="🌓 Переключить тему", command=self.toggle_theme,
                                   bg='#607d8b', fg='white', font=('Segoe UI', 9))
        self.theme_btn.pack(pady=5, padx=10, fill='x')

        self.load_frame = tk.LabelFrame(self.left_frame, text="📂 Загрузка чата", font=('Segoe UI', 10, 'bold'), padx=5, pady=5)
        self.load_frame.pack(fill='x', padx=10, pady=5)
        tk.Label(self.load_frame, text="Путь к папке:", anchor='w').pack(fill='x', padx=5, pady=(5,0))
        self.path_entry = tk.Entry(self.load_frame, font=('Segoe UI', 9))
        self.path_entry.pack(fill='x', padx=5, pady=2)
        btn_frame = tk.Frame(self.load_frame)
        btn_frame.pack(fill='x', padx=5, pady=5)
        self.browse_button = tk.Button(btn_frame, text="📁 Выбрать папку", command=self.browse_directory)
        self.browse_button.pack(side='left', padx=2)
        self.load_button = tk.Button(btn_frame, text="⬇️ Загрузить чат", command=self.load_messages)
        self.load_button.pack(side='left', padx=2)

        self.thresh_frame = tk.LabelFrame(self.left_frame, text="🎯 Порог уверенности", font=('Segoe UI', 10, 'bold'), padx=5, pady=5)
        self.thresh_frame.pack(fill='x', padx=10, pady=5)
        self.threshold_scale = tk.Scale(self.thresh_frame, from_=0.1, to=0.9, resolution=0.1,
                                        orient=tk.HORIZONTAL, length=200, command=self.on_threshold_change)
        self.threshold_scale.set(0.5)
        self.threshold_scale.pack(pady=5)
        self.threshold_label = tk.Label(self.thresh_frame, text="Текущий порог: 0.5")
        self.threshold_label.pack()
        tk.Label(self.thresh_frame, text="Сообщения ниже порога считаются «Не токсичными»",
                 font=('Segoe UI', 8), fg='gray').pack(pady=2)

        self.search_frame = tk.LabelFrame(self.left_frame, text="🔎 Поиск по классу", font=('Segoe UI', 10, 'bold'), padx=5, pady=5)
        self.search_frame.pack(fill='x', padx=10, pady=5)
        tk.Label(self.search_frame, text="Класс:").pack(anchor='w', padx=5)

        # ======== ОБНОВЛЕННЫЙ ВЫПАДАЮЩИЙ СПИСОК ========
        self.combobox = ttk.Combobox(
            self.search_frame,
            values=[
                "Все сообщения",
                *self.analyser.model.labels,
                "Все токсичные"
            ],
            state='readonly'
        )
        self.combobox.set("Все сообщения")
        self.combobox.pack(fill='x', padx=5, pady=2)
        # =============================================

        self.analys_button = tk.Button(self.search_frame, text="🔍 Найти и подсветить", command=self.analyze,
                                       bg='#f39c12', fg='white')
        self.analys_button.pack(fill='x', padx=5, pady=5)

        self.action_frame = tk.LabelFrame(self.left_frame, text="⚙️ Действия", font=('Segoe UI', 10, 'bold'), padx=5, pady=5)
        self.action_frame.pack(fill='x', padx=10, pady=5)
        self.stats_button = tk.Button(self.action_frame, text="📊 Показать статистику", command=self.show_stats_window,
                                      bg='#9b59b6', fg='white')
        self.stats_button.pack(fill='x', padx=5, pady=2)
        self.detailed_stats_button = tk.Button(self.action_frame, text="📈 Детальная статистика",
                                               command=self.show_detailed_statistics,
                                               bg='#1abc9c', fg='white')
        self.detailed_stats_button.pack(fill='x', padx=5, pady=2)
        self.export_button = tk.Button(self.action_frame, text="💾 Экспорт отчета", command=self.export_report,
                                       bg='#e67e22', fg='white')
        self.export_button.pack(fill='x', padx=5, pady=2)

        nav_frame = tk.Frame(self.action_frame)
        nav_frame.pack(fill='x', padx=5, pady=5)
        self.prev_btn = tk.Button(nav_frame, text="◀ Пред.", command=self.prev_match, state='disabled',
                                  bg='#3498db', fg='white')
        self.prev_btn.pack(side=tk.LEFT, padx=2)
        self.next_btn = tk.Button(nav_frame, text="След. ▶", command=self.next_match, state='disabled',
                                  bg='#3498db', fg='white')
        self.next_btn.pack(side=tk.LEFT, padx=2)
        self.match_counter_label = tk.Label(nav_frame, text="", bg=self.light_colors['status_bg'], fg='#2c3e50')
        self.match_counter_label.pack(side=tk.LEFT, padx=5)

        self.right_frame = tk.Frame(main_paned)
        main_paned.add(self.right_frame, stretch='always')
        self.text_container = tk.Frame(self.right_frame)
        self.text_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        scrollbar = ttk.Scrollbar(self.text_container)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.text_widget = tk.Text(self.text_container, wrap="word", yscrollcommand=scrollbar.set,
                                   font=('Segoe UI', 10), relief=tk.FLAT, borderwidth=0)
        self.text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.text_widget.yview)

        self.bottom_frame = tk.Frame(self.root, height=50)
        self.bottom_frame.pack(side=tk.BOTTOM, fill=tk.X)
        self.progress_label = tk.Label(self.bottom_frame, text="✅ Готов к работе", anchor='w', font=('Segoe UI', 9))
        self.progress_label.pack(side=tk.LEFT, padx=10, pady=5)
        self.loader = AnimatedLoader(self.bottom_frame, bg_color='#d5d5d5', size=16)
        self.loader.pack(side=tk.RIGHT, padx=10, pady=5)
        self.loader.pack_forget()

    def browse_directory(self):
        d = filedialog.askdirectory()
        if d:
            self.path_entry.delete(0, tk.END)
            self.path_entry.insert(0, d)

    def set_ui_state(self, enabled):
        state = "normal" if enabled else "disabled"
        for btn in [self.browse_button, self.load_button, self.analys_button, self.stats_button,
                    self.export_button, self.detailed_stats_button, self.prev_btn, self.next_btn]:
            btn.config(state=state)
        self.combobox.config(state=state if enabled else 'disabled')
        self.threshold_scale.config(state=state)

    def start_progress(self, msg="Обработка..."):
        self.progress_label.config(text=f"⏳ {msg}")
        self.loader.pack(side=tk.RIGHT, padx=10, pady=5)
        self.loader.start_animation()
        self.set_ui_state(False)
        self.is_processing = True
        logging.info(msg)

    def stop_progress(self, msg="Готово"):
        self.loader.stop_animation()
        self.loader.pack_forget()
        self.progress_label.config(text=f"✅ {msg}")
        self.set_ui_state(True)
        self.is_processing = False
        logging.info(msg)

    def on_threshold_change(self, value):
        self.confidence_threshold = float(value)
        self.threshold_label.config(text=f"Текущий порог: {value}")
        if self.analyser.messages:
            self._display_messages()

    def load_messages(self):
        if self.is_processing:
            return
        path = self.path_entry.get()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Ошибка", "Укажите корректный путь к папке с чатом")
            return
        self.start_progress("Загрузка и анализ...")
        threading.Thread(target=self._load_messages_thread, args=(path,), daemon=True).start()

    def _load_messages_thread(self, path):
        try:
            self.analyser.messages.clear()
            self.analyser.preds.clear()
            self.analyser.probas.clear()
            self.analyser.sentiments.clear()
            self.root.after(0, lambda: self.progress_label.config(text="📄 Парсинг..."))
            # === ИЗМЕНЕНИЕ ДЛЯ УСКОРЕНИЯ: batch_size=8 ===
            self.analyser.explore(path, batch_size=8)
            self.root.after(0, self._display_messages)
        except Exception as e:
            err_msg = str(e)
            self.root.after(0, lambda: self._show_error(err_msg))
        finally:
            self.root.after(0, lambda: self.stop_progress("Загрузка завершена"))

    def _display_messages(self):
        self.text_widget.delete("1.0", tk.END)
        self.message_positions.clear()
        if not self.analyser.messages:
            self.text_widget.insert(tk.END, "Сообщения не найдены.")
            return

        insert_args = []
        char_offset = 0

        def append_segment(text, *tags):
            nonlocal char_offset
            if not text:
                return
            insert_args.extend((text, tuple(tags)))
            char_offset += len(text)

        for i, msg in enumerate(self.analyser.messages):
            self.message_positions[i] = f"1.0 + {char_offset} chars"

            append_segment("➖" * 50 + "\n", "bold")
            append_segment("👤 АВТОР: ", "bold")
            append_segment(f"{msg['sender']}\n", "author")
            append_segment("💬 ТЕКСТ: ", "bold")
            append_segment(f"{msg['text']}\n")

            if i < len(self.analyser.preds) and i < len(self.analyser.probas):
                pred = self.analyser.preds[i]
                conf = np.max(self.analyser.probas[i])
                eff = pred if conf >= self.confidence_threshold else "Не токсичность"
                append_segment("🏷️ КЛАСС: ", "bold")
                append_segment(
                    f"{eff} ",
                    *(['toxic'] if eff != "Не токсичность" else [])
                )
                append_segment(f"(уверенность: {conf:.3f})\n")

            if i < len(self.analyser.sentiments):
                sent = self.analyser.sentiments[i]['sentiment']
                sent_conf = self.analyser.sentiments[i]['confidence']
                sent_tag = {
                    'позитивный': 'positive',
                    'негативный': 'negative'
                }.get(sent, 'neutral')
                append_segment("💭 ТОНАЛЬНОСТЬ: ", "bold")
                append_segment(f"{sent} ", sent_tag)
                append_segment(f"(уверенность: {sent_conf:.3f})\n")

            append_segment("➖" * 50 + "\n\n", "bold")

        self.text_widget.insert(tk.END, *insert_args)

        self.text_widget.see("1.0")

    def analyze(self):
        if self.is_processing or not self.analyser.messages:
            return
        crit = self.combobox.get()
        if not crit:
            return
        self.start_progress(f"Поиск: {crit}...")
        threading.Thread(target=self._analyze_thread, args=(crit,), daemon=True).start()

    def _analyze_thread(self, crit):
        try:
            matches = []
            for i, msg in enumerate(self.analyser.messages):
                if i >= len(self.analyser.preds) or i >= len(self.analyser.probas):
                    continue
                pred = self.analyser.preds[i]
                conf = np.max(self.analyser.probas[i])
                eff = pred if conf >= self.confidence_threshold else "Не токсичность"
                ok = False
                if crit == "Все сообщения":
                    ok = True
                elif crit == "Все токсичные":
                    ok = (eff != "Не токсичность")
                else:
                    ok = (eff == crit)
                if ok:
                    matches.append(i)
            self.root.after(0, lambda: self._show_search_results(crit, matches))
        except Exception as e:
            err_msg = str(e)
            self.root.after(0, lambda: self._show_error(err_msg))
        finally:
            self.root.after(0, lambda: self.stop_progress("Поиск завершён"))

    def _show_search_results(self, criteria, match_indices):
        if not match_indices:
            messagebox.showinfo("Результат", "Сообщения не найдены")
            return

        self.match_indices = match_indices
        self.current_match = -1
        self.prev_btn.config(state='normal')
        self.next_btn.config(state='normal')
        self.match_counter_label.config(text=f"0/{len(match_indices)}")

        win = tk.Toplevel(self.root)
        win.title(f"Результаты поиска: {criteria} (найдено: {len(match_indices)})")
        win.geometry("800x500")
        colors = self.light_colors if self.current_theme == 'light' else self.dark_colors
        win.configure(bg=colors['bg'])
        text_area = tk.Text(win, wrap=tk.WORD, font=('Segoe UI', 10),
                            bg=colors['text_bg'], fg=colors['text_fg'])
        scroll = ttk.Scrollbar(win, command=text_area.yview)
        text_area.configure(yscrollcommand=scroll.set)
        text_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        text_area.tag_configure("author_blue", foreground="blue" if self.current_theme == 'light' else "#66ccff",
                                font=('Segoe UI', 10, 'bold'))
        text_area.tag_configure("normal", foreground=colors['text_fg'])
        text_area.tag_configure("meta", foreground="gray", font=('Segoe UI', 9))

        # ======== ОБНОВЛЁННЫЙ СЛОВАРЬ ЦВЕТОВ ДЛЯ КЛАССОВ ========
        class_colors = {
            'Не токсичность': '#2ecc71',
            'Токсичность': '#e74c3c',
            'Крайняя токсичность': '#c0392b',
            'Непристойность': '#9b59b6',
            'Угроза': '#f39c12',
            'Оскорбление': '#e67e22',
            'Дискриминация по признаку': '#d35400',
            'Сексуальный контент': '#8e44ad',
            'Дискриминация': '#e67e22',
            'Призыв к насилию': '#c0392b',
            'Клевета': '#16a085',
            'Спам/реклама': '#95a5a6'
        }
        for cls, color in class_colors.items():
            text_area.tag_configure(f"class_{cls}", foreground=color, font=('Segoe UI', 10, 'bold'))
        # ======================================================

        for idx, msg_index in enumerate(match_indices):
            msg = self.analyser.messages[msg_index]
            sender = msg.get('sender', 'Неизвестный')
            text = msg.get('text', '')
            if len(text) > 150:
                text = text[:150] + "..."
            pred = self.analyser.preds[msg_index] if msg_index < len(self.analyser.preds) else "Неизвестно"
            conf = np.max(self.analyser.probas[msg_index]) if msg_index < len(self.analyser.probas) else 0
            eff = pred if conf >= self.confidence_threshold else "Не токсичность"

            text_area.insert(tk.END, f"{idx+1}. ", "normal")
            text_area.insert(tk.END, f"{sender}", "author_blue")
            text_area.insert(tk.END, f": {text}\n", "normal")
            text_area.insert(tk.END, f"   [Класс: ", "meta")
            class_tag = f"class_{eff}" if eff in class_colors else "meta"
            text_area.insert(tk.END, f"{eff}", class_tag)
            text_area.insert(tk.END, f", уверенность: {conf:.2f}]\n\n", "meta")

        text_area.config(state=tk.DISABLED)

        def on_double_click(event):
            try:
                index = text_area.index(f"@{event.x},{event.y}")
                line = int(index.split('.')[0])
                msg_number = (line - 1) // 4
                if 0 <= msg_number < len(match_indices):
                    target_idx = match_indices[msg_number]
                    self._goto_match(target_idx)
                    win.destroy()
            except Exception as e:
                logging.error(f"Ошибка при переходе: {e}")

        text_area.bind("<Double-Button-1>", on_double_click)
        tk.Button(win, text="Закрыть", command=win.destroy, bg='#95a5a6', fg='white').pack(pady=10)

    def _goto_match(self, msg_index):
        if msg_index not in self.message_positions:
            logging.warning(f"Позиция сообщения {msg_index} не найдена")
            return
        pos = self.message_positions[msg_index]
        self.text_widget.see(pos)
        self.text_widget.tag_remove("highlight", "1.0", tk.END)
        end_pos = self.text_widget.search("➖" * 50, pos, tk.END)
        if not end_pos:
            end_pos = tk.END
        self.text_widget.tag_add("highlight", pos, end_pos)
        self.root.after(3000, lambda: self.text_widget.tag_remove("highlight", pos, end_pos))

        if msg_index in self.match_indices:
            self.current_match = self.match_indices.index(msg_index)
            self.match_counter_label.config(text=f"{self.current_match+1}/{len(self.match_indices)}")

    def prev_match(self):
        if self.match_indices and self.current_match > 0:
            self.current_match -= 1
            self._goto_match(self.match_indices[self.current_match])

    def next_match(self):
        if self.match_indices and self.current_match < len(self.match_indices)-1:
            self.current_match += 1
            self._goto_match(self.match_indices[self.current_match])

    # ---------------------- СТАТИСТИКА ----------------------
    def show_stats_window(self):
        if not self.analyser.messages or not self.analyser.preds:
            messagebox.showwarning("Ошибка", "Нет данных")
            return
        win = tk.Toplevel(self.root)
        win.title("📊 Статистика токсичности и тональности")
        win.geometry("900x700")
        colors = self.light_colors if self.current_theme == 'light' else self.dark_colors
        win.configure(bg=colors['bg'])

        stats = {}
        conf_list = []
        for i, pred in enumerate(self.analyser.preds):
            if i < len(self.analyser.probas):
                c = np.max(self.analyser.probas[i])
                conf_list.append(c)
                eff = pred if c >= self.confidence_threshold else "Не токсичность"
                stats[eff] = stats.get(eff, 0) + 1
        total = len(self.analyser.preds)

        # ======== ОБНОВЛЁННЫЙ ЦВЕТОВОЙ СЛОВАРЬ ========
        color_map = {
            'Не токсичность': '#2ecc71',
            'Токсичность': '#e74c3c',
            'Крайняя токсичность': '#c0392b',
            'Непристойность': '#9b59b6',
            'Угроза': '#f39c12',
            'Оскорбление': '#e67e22',
            'Дискриминация по признаку': '#d35400',
            'Сексуальный контент': '#8e44ad',
            'Дискриминация': '#e67e22',
            'Призыв к насилию': '#c0392b',
            'Клевета': '#16a085',
            'Спам/реклама': '#95a5a6'
        }
        # =============================================

        pie_frame = tk.LabelFrame(win, text="Распределение по классам", font=('Segoe UI', 11, 'bold'),
                                  bg=colors['frame_bg'], fg=colors['text_fg'])
        pie_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        canvas = tk.Canvas(pie_frame, width=400, height=400, bg=colors['canvas_bg'], highlightthickness=1, relief='solid')
        canvas.pack(pady=10)
        if stats:
            labels = list(stats.keys())
            sizes = list(stats.values())
            colors_sec = [color_map.get(l, '#95a5a6') for l in labels]
            cx, cy, r = 200, 200, 150
            start = 0
            for i, (lbl, sz, col) in enumerate(zip(labels, sizes, colors_sec)):
                angle = sz / total * 360
                canvas.create_arc(cx-r, cy-r, cx+r, cy+r, start=start, extent=angle, fill=col, outline='white')
                start += angle
        else:
            canvas.create_text(200, 200, text="Нет данных", font=('Segoe UI', 14), fill=colors['text_fg'])
        legend_frame = tk.Frame(pie_frame, bg=colors['frame_bg'])
        legend_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=10)
        for lbl, sz in sorted(stats.items(), key=lambda x: x[1], reverse=True):
            perc = sz / total * 100
            color = color_map.get(lbl, '#95a5a6')
            tk.Label(legend_frame, text=f"● {lbl}: {sz} ({perc:.1f}%)", fg=color,
                     bg=colors['frame_bg'], font=('Segoe UI', 10)).pack(anchor='w', padx=20)

        hist_frame = tk.LabelFrame(win, text="Распределение уверенности", font=('Segoe UI', 11, 'bold'),
                                   bg=colors['frame_bg'], fg=colors['text_fg'])
        hist_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        hist_canvas = tk.Canvas(hist_frame, width=400, height=400, bg=colors['canvas_bg'], highlightthickness=1, relief='solid')
        hist_canvas.pack(pady=10)
        if conf_list:
            bins = 15
            hist, edges = np.histogram(conf_list, bins=bins, range=(0,1))
            max_h = max(hist) if len(hist) > 0 else 1
            w = 300 / bins
            x0 = 50
            y_base = 350
            for i, (h, left) in enumerate(zip(hist, edges[:-1])):
                height = (h / max_h) * 250
                x = x0 + i * w
                hist_canvas.create_rectangle(x, y_base - height, x + w - 2, y_base, fill='skyblue', outline='blue')
                hist_canvas.create_text(x + w/2, y_base + 10, text=f"{left:.1f}", angle=45, anchor='nw', font=('Segoe UI', 8), fill=colors['text_fg'])
            hist_canvas.create_line(40, y_base, 40, y_base - 260, width=2, fill=colors['text_fg'])
            hist_canvas.create_line(40, y_base, x0 + bins*w, y_base, width=2, fill=colors['text_fg'])
            hist_canvas.create_text(20, y_base - 130, text="Кол-во", angle=90, font=('Segoe UI', 9), fill=colors['text_fg'])
            thr_x = x0 + self.confidence_threshold * 300
            hist_canvas.create_line(thr_x, y_base, thr_x, y_base - 260, fill='red', width=2, dash=(4,4))
            hist_canvas.create_text(thr_x + 5, y_base - 20, text=f"Порог {self.confidence_threshold}", fill='red', anchor='w', font=('Segoe UI', 8))
        else:
            hist_canvas.create_text(200, 200, text="Нет данных", font=('Segoe UI', 14), fill=colors['text_fg'])

        if self.analyser.sentiments:
            sent_stats = {}
            for s in self.analyser.sentiments:
                sent_stats[s['sentiment']] = sent_stats.get(s['sentiment'], 0) + 1
            sent_frame = tk.LabelFrame(win, text="Тональность сообщений", font=('Segoe UI', 11, 'bold'),
                                       bg=colors['frame_bg'], fg=colors['text_fg'])
            sent_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)
            for sent, cnt in sent_stats.items():
                perc = cnt / total * 100
                color = {'позитивный': 'green', 'нейтральный': 'gray', 'негативный': 'red'}.get(sent, 'black')
                tk.Label(sent_frame, text=f"● {sent}: {cnt} ({perc:.1f}%)", fg=color,
                         bg=colors['frame_bg'], font=('Segoe UI', 10)).pack(side=tk.LEFT, padx=20)

        tk.Button(win, text="Закрыть", command=win.destroy, bg='#95a5a6', fg='white').pack(pady=10)

    def show_detailed_statistics(self):
        if not self.analyser.messages:
            messagebox.showwarning("Ошибка", "Нет данных")
            return
        win = tk.Toplevel(self.root)
        win.title("📈 Детальная статистика")
        win.geometry("700x600")
        colors = self.light_colors if self.current_theme == 'light' else self.dark_colors
        win.configure(bg=colors['bg'])
        text_area = tk.Text(win, wrap=tk.WORD, font=('Segoe UI', 10),
                            bg=colors['text_bg'], fg=colors['text_fg'])
        scroll = ttk.Scrollbar(win, command=text_area.yview)
        text_area.configure(yscrollcommand=scroll.set)
        text_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        total = len(self.analyser.preds)
        stats = {}
        class_conf = {}
        conf_all = []
        for i, pred in enumerate(self.analyser.preds):
            if i < len(self.analyser.probas):
                c = np.max(self.analyser.probas[i])
                conf_all.append(c)
                eff = pred if c >= self.confidence_threshold else "Не токсичность"
                stats[eff] = stats.get(eff, 0) + 1
                class_conf.setdefault(eff, []).append(c)

        text_area.insert(tk.END, "📊 ДЕТАЛЬНАЯ СТАТИСТИКА АНАЛИЗА\n", "bold")
        text_area.insert(tk.END, "=" * 50 + "\n\n")
        text_area.insert(tk.END, f"Всего сообщений: {total}\n")
        text_area.insert(tk.END, f"Порог уверенности: {self.confidence_threshold}\n\n")
        text_area.insert(tk.END, "КЛАССЫ ТОКСИЧНОСТИ:\n", "bold")
        for cls, cnt in sorted(stats.items(), key=lambda x: x[1], reverse=True):
            perc = cnt / total * 100
            avg = np.mean(class_conf.get(cls, [0]))
            text_area.insert(tk.END, f"• {cls}: {cnt} ({perc:.1f}%)  |  средняя уверенность: {avg:.3f}\n")

        if self.analyser.sentiments:
            sent_stats = {}
            sent_conf = {}
            for s in self.analyser.sentiments:
                sent_stats[s['sentiment']] = sent_stats.get(s['sentiment'], 0) + 1
                sent_conf.setdefault(s['sentiment'], []).append(s['confidence'])
            text_area.insert(tk.END, "\nТОНАЛЬНОСТЬ СООБЩЕНИЙ:\n", "bold")
            for sent, cnt in sorted(sent_stats.items(), key=lambda x: x[1], reverse=True):
                perc = cnt / total * 100
                avg_conf = np.mean(sent_conf.get(sent, [0]))
                text_area.insert(tk.END, f"• {sent}: {cnt} ({perc:.1f}%)  |  средняя уверенность: {avg_conf:.3f}\n")

        if conf_all:
            text_area.insert(tk.END, "\nОБЩАЯ УВЕРЕННОСТЬ (токсичность):\n", "bold")
            text_area.insert(tk.END, f"Средняя: {np.mean(conf_all):.3f}\n")
            text_area.insert(tk.END, f"Макс: {np.max(conf_all):.3f}\n")
            text_area.insert(tk.END, f"Мин: {np.min(conf_all):.3f}\n")
        text_area.config(state=tk.DISABLED)
        tk.Button(win, text="Закрыть", command=win.destroy, bg='#95a5a6', fg='white').pack(pady=10)

    # ---------------------- ЭКСПОРТ ----------------------
    def export_report(self):
        if not self.analyser.messages:
            messagebox.showwarning("Ошибка", "Нет данных")
            return
        filetypes = [
            ("JSON", "*.json"),
            ("CSV", "*.csv"),
            ("Excel", "*.xlsx"),
            ("HTML", "*.html"),
            ("PDF", "*.pdf")
        ]
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=filetypes)
        if not path:
            return
        try:
            ReportExporter(
                self.analyser, self.confidence_threshold
            ).export(path)
            messagebox.showinfo("Успех", f"Сохранено: {path}")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def _export_json(self, path):
        ReportExporter(self.analyser, self.confidence_threshold).export_json(path)

    def _export_csv(self, path):
        ReportExporter(self.analyser, self.confidence_threshold).export_csv(path)

    def _export_excel(self, path):
        ReportExporter(self.analyser, self.confidence_threshold).export_excel(path)

    def _export_html(self, path):
        ReportExporter(self.analyser, self.confidence_threshold).export_html(path)

    def _export_pdf(self, path):
        ReportExporter(self.analyser, self.confidence_threshold).export_pdf(path)

    def _show_error(self, msg):
        self.stop_progress("Ошибка")
        messagebox.showerror("Ошибка", msg)


def main():
    parser = argparse.ArgumentParser(description="Запуск ToxiSProject")
    parser.add_argument(
        "--desktop",
        action="store_true",
        help="Запустить старый настольный интерфейс Tkinter",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Адрес веб-сервера")
    parser.add_argument("--port", type=int, default=8000, help="Порт веб-сервера")
    args = parser.parse_args()

    if args.desktop:
        root = tk.Tk()
        ToxicAnalyzerApp(root)
        root.mainloop()
        return

    import uvicorn

    uvicorn.run("web_api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()