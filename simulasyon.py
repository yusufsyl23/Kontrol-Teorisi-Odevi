import numpy as np
import matplotlib.pyplot as plt

# --- Parametreler (Maraş ve Onat, 2026) ---
ms = 250.0      # gövde kütlesi (kg)
mu = 40.0       # tekerlek kütlesi (kg)
ks = 16000.0    # süspansiyon yay katsayısı (N/m)
cs = 1500.0     # amortisör sönüm katsayısı (N.s/m)
kt = 190000.0   # lastik yay katsayısı (N/m)

# --- Durum uzayı matrisleri: x = [zs, vs, zu, vu], u = zr ---
A = np.array([[0,       1,       0,             0],
              [-ks/ms, -cs/ms,   ks/ms,         cs/ms],
              [0,       0,       0,             1],
              [ks/mu,   cs/mu,  -(ks+kt)/mu,   -cs/mu]])
B = np.array([0, 0, 0, kt/mu])

# --- Kararlılık: özdeğerler ve en büyük zaman adımı ---
ozdeger = np.linalg.eigvals(A)
dt_max = np.min(-2*ozdeger.real / np.abs(ozdeger)**2)
print("Özdeğerler:", np.round(ozdeger, 3))
print("dt_max = %.5f s" % dt_max)


# --- İleri Euler ile özyinelemeli çözüm ---
def euler(yol, dt, T):
    N = int(round(T/dt))
    t = np.arange(N+1)*dt
    u = np.array([yol(tk) for tk in t])
    x = np.zeros((N+1, 4))              # başlangıç koşulları sıfır
    for k in range(N):
        x[k+1] = x[k] + dt*(A @ x[k] + B*u[k])
    ivme = x @ A[1]                     # gövde ivmesi
    return t, x, u, ivme


# --- Yol girişleri ---
def basamak(t):
    return 0.05                         # 5 cm yükseklik


def kasis(v_kmh, Z=0.05, L=3.6):
    t_gecis = L/(v_kmh/3.6)             # kasisi geçme süresi (s)
    return lambda t: Z*np.sin(np.pi*t/t_gecis) if t < t_gecis else 0.0


# --- Basamak girişi için analitik çözüm (karşılaştırma) ---
def analitik(t):
    w, V = np.linalg.eig(A)
    xd = -np.linalg.solve(A, B*0.05)    # denge noktası
    c = np.linalg.solve(V, -xd)
    return xd + ((V*c) @ np.exp(np.outer(w, t))).real.T


# --- 1) Basamak cevabı ---
dt = 0.0001
t, x, u, a = euler(basamak, dt, 3.0)
zs, zu = x[:, 0], x[:, 2]
asim = (zs.max()-0.05)/0.05*100
disarida = np.where(np.abs(zs-0.05) > 0.02*0.05)[0]
print("Gövde tepe: %.2f mm (t=%.3f s), aşım %%%.1f" % (zs.max()*1000, t[zs.argmax()], asim))
print("Tekerlek tepe: %.2f mm (t=%.3f s)" % (zu.max()*1000, t[zu.argmax()]))
print("Yerleşme süresi (%%2): %.3f s" % t[disarida[-1]+1])
print("En büyük gövde ivmesi: %.2f m/s2" % np.abs(a).max())
print("Son değer: %.4f mm" % (zs[-1]*1000))
print("En küçük lastik kuvveti: %.0f N" % (kt*(u-zu) + (ms+mu)*9.81).min())

fig, ax = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True)
ax[0].plot(t, u*1000, 'k--', label='Yol')
ax[0].plot(t, zs*1000, 'b', label='Gövde')
ax[0].plot(t, zu*1000, 'r', lw=1, label='Tekerlek')
ax[0].set_ylabel('Yer değiştirme (mm)')
ax[0].legend()
ax[1].plot(t, (zs-zu)*1000, 'g')
ax[1].set_ylabel('Süspansiyon sapması (mm)')
ax[2].plot(t, a, 'm')
ax[2].set_ylabel('Gövde ivmesi (m/s²)')
ax[2].set_xlabel('Zaman (s)')
for e in ax:
    e.grid(True)
plt.tight_layout()
plt.savefig('sekil1_basamak.png', dpi=200)

# --- 2) Kasis geçişi ---
fig, ax = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
for v, renk in [(10, 'b'), (20, 'g'), (30, 'r')]:
    t, x, u, a = euler(kasis(v), dt, 3.0)
    lastik = kt*(u - x[:, 2]) + (ms+mu)*9.81    # lastiğin yola bastığı kuvvet
    rms = np.sqrt(np.mean(a**2))
    print("v=%d km/sa: gövde tepe %.1f mm, en küçük lastik kuvveti %.0f N"
          % (v, x[:, 0].max()*1000, lastik.min()))
    print("   en büyük ivme %.2f, RMS ivme %.2f m/s2" % (np.abs(a).max(), rms))
    ax[0].plot(t, x[:, 0]*1000, renk, label='%d km/sa' % v)
    ax[1].plot(t, a, renk, label='%d km/sa' % v)
ax[0].set_ylabel('Gövde yer değiştirmesi (mm)')
ax[1].set_ylabel('Gövde ivmesi (m/s²)')
ax[1].set_xlabel('Zaman (s)')
for e in ax:
    e.grid(True)
    e.legend()
plt.tight_layout()
plt.savefig('sekil2_kasis.png', dpi=200)

# --- 3) Zaman adımının etkisi ---
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for dt in [0.0001, 0.0005, 0.001, 0.002, 0.005, 0.0075, 0.008]:
    t, x, u, a = euler(basamak, dt, 3.0)
    hata = np.abs(x - analitik(t))*1000
    print("dt=%.4f: en büyük hata gövde %.3f mm, tekerlek %.3f mm"
          % (dt, hata[:, 0].max(), hata[:, 2].max()))
    if dt in (0.001, 0.005):
        ax[0].plot(t, x[:, 2]*1000, label='Δt = %g s' % dt)
    if dt in (0.0075, 0.008):
        ax[1].plot(t, x[:, 2]*1000, lw=0.8, label='Δt = %g s' % dt)
t = np.linspace(0, 3, 3001)
ax[0].plot(t, analitik(t)[:, 2]*1000, 'k--', lw=1, label='Analitik')
ax[0].set_xlim(0, 0.6)
ax[0].set_ylabel('Tekerlek yer değiştirmesi (mm)')
for e in ax:
    e.set_xlabel('Zaman (s)')
    e.grid(True)
    e.legend()
plt.tight_layout()
plt.savefig('sekil3_zaman_adimi.png', dpi=200)
plt.show()
