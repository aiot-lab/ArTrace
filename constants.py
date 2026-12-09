import torch
import math

PI = math.pi
SPEED_OF_SOUND = 343.0
Z_AIR = 413.0 # this is the impedance of air at 20°C and 1 atm
EPS = 1e-6
FREQ_BAND = [20, 80, 125, 250, 500, 1000, 2000, 4000, 8000, 16000, 20000]