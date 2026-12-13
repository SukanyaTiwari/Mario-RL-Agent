
import sys
import pyglet

print("Python version:", sys.version)
print("Pyglet version:", pyglet.version)

try:
    import pyglet.window
    print("Pyglet window initialized successfully!")
except Exception as e:
    print("Pyglet window error:", repr(e))

