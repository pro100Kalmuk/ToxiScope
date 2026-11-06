import tkinter as tk


class AnimatedLoader:
    def __init__(self, parent, bg_color='#d5d5d5', size=20):
        self.parent = parent
        self.size = size
        self.colors = ['#e74c3c', '#3498db', '#2ecc71', '#f1c40f']
        self.circles = []
        self.active_index = 0
        self.animation_running = False
        self.after_id = None
        self.frame = tk.Frame(parent, bg=bg_color)
        for color in self.colors:
            label = tk.Label(
                self.frame,
                text="●",
                font=('Segoe UI', self.size),
                fg=color,
                bg=bg_color
            )
            label.pack(side=tk.LEFT, padx=5)
            self.circles.append(label)

    def pack(self, **kwargs):
        self.frame.pack(**kwargs)

    def pack_forget(self):
        self.frame.pack_forget()

    def start_animation(self):
        if self.animation_running:
            return
        self.animation_running = True
        self._animate_step()

    def _animate_step(self):
        if not self.animation_running:
            return
        for label in self.circles:
            label.config(fg='#cccccc')
        self.circles[self.active_index].config(
            fg=self.colors[self.active_index]
        )
        self.active_index = (self.active_index + 1) % len(self.circles)
        self.after_id = self.parent.after(300, self._animate_step)

    def stop_animation(self):
        self.animation_running = False
        if self.after_id:
            self.parent.after_cancel(self.after_id)
        for index, label in enumerate(self.circles):
            label.config(fg=self.colors[index])
