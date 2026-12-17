import tkinter as tk
from pathlib import Path
from PIL import Image,ImageTk
import json
window=tk.Tk()
window.title('Duet · Local portrait review')
label=tk.Label(window)
label.pack()
queue=iter(f for f in Path('data').glob('*.json') if not any(f.with_suffix(x).exists() for x in ['.ok','.skip']))
def advance(suffix=None):
    global current
    if suffix:
        current.with_suffix(suffix).touch()
    current=next(queue,None)
    if current is None:
        window.destroy()
        return
    r=json.loads(current.read_text())
    label.photo=ImageTk.PhotoImage(Image.open(current.with_suffix('.jpg')))
    label.configure(image=label.photo,compound='top',text=f"Target: {r['gender']}, age {r['age']}\nApprove only a single clearly adult, clothed, realistic portrait matching the target.")
tk.Button(window,text='Reject (also if unsure)',command=lambda:advance('.skip')).pack(side='left')
tk.Button(window,text='Approve adult',command=lambda:advance('.ok')).pack(side='right')
advance()
window.mainloop()
