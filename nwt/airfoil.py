import numpy as np

class Airfoil:
    def __init__(self, name, x, y):
        self.name = name
        self.x = np.array(x, dtype=float)
        self.y = np.array(y, dtype=float)

        if len(self.x) != len(self.y):
            raise ValueError("x and y must have the same length")

        if len(self.x) < 3:
            raise ValueError("Airfoil must have at least three points")

        if np.hypot(self.x[0] - self.x[-1], self.y[0] - self.y[-1]) > 0.01:
            raise ValueError("Airfoil must be closed (first and last points must be the same)")

        
    def __repr__(self):
        return f"Airfoil(name={self.name}, length={len(self.x)})"

    @classmethod
    def naca4(cls, code, n=100):
        m = int(code[0]) / 100      # max camber, as a fraction of chord
        p = int(code[1]) / 10       # where the max camber sits
        t = int(code[2:]) / 100     # thickness

        beta = np.linspace(0, np.pi, n)
        x = (1 - np.cos(beta)) / 2  # 0 to 1, bunched at the nose and tail

        # the spine (camber line) and its slope
        if m == 0:
            y_camber = np.zeros_like(x)
            slope = np.zeros_like(x)
        else:
            y_camber = np.where(
                x < p,
                m / p**2 * (2 * p * x - x**2),
                m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x - x**2),
            )
            slope = np.where(
                x < p,
                2 * m / p**2 * (p - x),
                2 * m / (1 - p)**2 * (p - x),
            )

        # half-thickness at each x
        y_thickness = 5 * t * (
            0.2969 * np.sqrt(x)
            - 0.1260 * x
            - 0.3516 * x**2
            + 0.2843 * x**3
            - 0.1015 * x**4
        )

        # wrap the thickness around the spine, perpendicular to it
        theta = np.arctan(slope)
        x_upper = x - y_thickness * np.sin(theta)
        y_upper = y_camber + y_thickness * np.cos(theta)
        x_lower = x + y_thickness * np.sin(theta)
        y_lower = y_camber - y_thickness * np.cos(theta)

        # one loop: trailing edge, over the top to the nose, back underneath
        x_all = np.concatenate([x_upper[::-1], x_lower[1:]])
        y_all = np.concatenate([y_upper[::-1], y_lower[1:]])
        return cls(f"NACA {code}", x_all, y_all)

    @property
    def area(self):
        """Calculate the area of the airfoil using the shoelace formula."""
        return 0.5 * np.abs(np.dot(self.x, np.roll(self.y, 1)) - np.dot(self.y, np.roll(self.x, 1)))

    @property
    def max_thickness(self):
        """Largest gap between the upper and lower surface at the same x."""
        i = np.argmin(self.x)                       # the nose
        x_up = self.x[:i + 1][::-1]                 # upper surface, nose to trailing edge
        y_up = self.y[:i + 1][::-1]
        x_lo = self.x[i:]                           # lower surface, nose to trailing edge
        y_lo = self.y[i:]
        y_lo_at_up = np.interp(x_up, x_lo, y_lo)    # lower surface's y at the upper x values
        return np.max(y_up - y_lo_at_up)

    def plot(self, ax=None, **kwargs):
        """Plot the airfoil shape."""
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots()
        ax.plot(self.x, self.y, **kwargs)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title(self.name)
        return ax