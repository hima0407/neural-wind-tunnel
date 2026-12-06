"""Air properties for NWT: ISA atmosphere, Sutherland viscosity, Reynolds and Mach numbers.

All inputs and outputs are SI: m, s, K, Pa, kg/m^3, Pa·s.

    Raises:
        ValueError: if altitude is outside 0–11,000 m.
"""
import math

# ISA sea-level values and troposphere constants
T0 = 288.15         # K, sea-level temperature
P0 = 101325.0       # Pa, sea-level pressure
LAPSE = 0.0065      # K/m, temperature lapse rate
R_AIR = 287.05      # J/(kg·K), gas constant for air
GAMMA = 1.4         # (none), ratio of specific heats
H_MAX = 11000.0     # m, top of the troposphere

# Sutherland's law
MU_REF = 1.716e-5   # Pa·s, viscosity at T_REF
T_REF = 273.15      # K, reference temperature
S_SUTH = 110.4      # K, Sutherland constant


G0 = 9.80665        # m/s², standard gravity
def isa(altitude: float) -> tuple[float, float, float]:
    """Calculate ISA air properties at a given altitude.

    Args:
        altitude (float): Altitude in meters.

    Returns:
        tuple: Temperature (K), Pressure (Pa), Density (kg/m^3)
    """
    if altitude < 0 or altitude > H_MAX:
        raise ValueError(f"altitude must be between 0 and {H_MAX:.0f} m, got {altitude}")

    # Calculate temperature
    temperature = T0 - LAPSE * altitude

    # Calculate pressure using the barometric formula
    pressure = P0 * (temperature / T0) ** (G0 / (LAPSE * R_AIR))

    # Calculate density using the ideal gas law
    density = pressure / (R_AIR * temperature)

    return (temperature, pressure, density)


def viscosity(T: float) -> float:
    """Calculate dynamic viscosity of air using Sutherland's law.

    Args:
        T (float): Temperature in Kelvin.

    Returns:
        float: Dynamic viscosity in Pa·s.
    """

    if T <= 0:
        raise ValueError(f"T must be positive (K), got {T}")

    return MU_REF * (T / T_REF) ** 1.5 * (T_REF + S_SUTH) / (T + S_SUTH)


def reynolds(V: float, c: float, *, h: float = 0.0) -> float:
    """Calculate Reynolds number.

    Args:
        V (float): Velocity in m/s.
        c (float): Characteristic length in m.
        h (float, optional): Altitude in m. Defaults to 0.0.

    Returns:
        float: Reynolds number (dimensionless).
    """

    if c <= 0:
        raise ValueError(f"chord c must be positive (m), got {c}")

    _, _, rho = isa(h)
    T, _, _ = isa(h)
    mu = viscosity(T)
    return rho * V * c / mu


def mach(V: float, *, h: float = 0.0) -> float:
    """Calculate Mach number.

    Args:
        V (float): Velocity in m/s.
        h (float, optional): Altitude in m. Defaults to 0.0.

    Returns:
        float: Mach number (dimensionless).
    """
    T, _, _ = isa(h)
    a = math.sqrt(GAMMA * R_AIR * T)  # Speed of sound
    return V / a

if __name__ == "__main__":
    print(isa(11000))