// Direct algebraic evaluation of the installed OpenLB model templates.
// No lattice, geometry, collision operator, or simulation is constructed.
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "core/platform/dispatch.h"
#include "core/fields.h"
#include "core/fieldParametersD.h"
#include "core/data.h"
#include "utilities/vectorHelpers.h"
#include "dynamics/nonNewtonianBGKdynamics.h"

namespace {
constexpr double mu_newtonian = 0.0035;  // Pa s
constexpr double mu_c = 0.0035;          // Pa s
constexpr double tau_c = 0.004;          // Pa
constexpr double mu_zero = 0.16;         // Pa s
constexpr double mu_inf = 0.0035;        // Pa s
constexpr double lambda = 8.2;           // s
constexpr double a = 0.64;
constexpr double n = 0.2128;

// The installed functions accept any PARAMETERS exposing get<FIELD>().
// This adapter supplies constants only; all non-Newtonian viscosity algebra
// is executed by the actual installed OpenLB functions below.
struct PaperParameters {
  template <typename FIELD>
  double get() const {
    if constexpr (std::is_same_v<FIELD, olb::visco::K_ZERO>) {
      return std::sqrt(tau_c);
    } else if constexpr (std::is_same_v<FIELD, olb::visco::K_ONE>) {
      return std::sqrt(mu_c);
    } else if constexpr (std::is_same_v<FIELD, olb::visco::MU_ZERO>) {
      return mu_zero;
    } else if constexpr (std::is_same_v<FIELD, olb::visco::MU_INF>) {
      return mu_inf;
    } else if constexpr (std::is_same_v<FIELD, olb::visco::LAMBDA>) {
      return lambda;
    } else if constexpr (std::is_same_v<FIELD, olb::visco::A>) {
      return a;
    } else if constexpr (std::is_same_v<FIELD, olb::visco::N>) {
      return n;
    } else {
      static_assert(!std::is_same_v<FIELD, FIELD>, "Unknown parameter");
    }
  }
};
}  // namespace

int main(int argc, char* argv[]) {
  try {
    if (argc != 2) throw std::runtime_error("Usage: viscosity_check shear_rates.txt");
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("Cannot open shear-rate input");
    PaperParameters parameters;
    std::cout << "Newtonian viscosity (Pa s),Casson viscosity (Pa s),"
                 "Carreau–Yasuda viscosity (Pa s),Shear rate (s^-1)\n";
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    double g;
    std::size_t count = 0;
    while (input >> g) {
      if (!std::isfinite(g) || g < 0.05 || g > 500.) {
        throw std::runtime_error("Shear rate must be within [0.05, 500] s^-1");
      }
      const double casson = olb::visco::Casson::computeViscosity(parameters, g);
      const double carreau = olb::visco::CarreauYasuda::computeViscosity(parameters, g);
      if (!std::isfinite(casson) || !std::isfinite(carreau) ||
          casson < 0. || carreau < 0.) {
        throw std::runtime_error("Invalid viscosity returned by OpenLB");
      }
      std::cout << mu_newtonian << ',' << casson << ',' << carreau << ',' << g << '\n';
      ++count;
    }
    if (!input.eof() || count != 26) {
      throw std::runtime_error("Expected exactly 26 valid numeric shear rates");
    }
    if (!std::cout) throw std::runtime_error("Writing numerical output failed");
    std::cerr << "PASS: evaluated " << count << " shear rates on CPU, double precision.\n"
              << "OpenLB installed header: dynamics/nonNewtonianBGKdynamics.h\n"
              << "Functions: olb::visco::Casson::computeViscosity and "
                 "olb::visco::CarreauYasuda::computeViscosity\n"
              << "All inputs: SI. All outputs: dynamic viscosity in Pa s.\n"
              << "mu_Newtonian=0.0035; mu_c=0.0035; tau_c=0.004; "
                 "mu_0=0.16; mu_inf=0.0035; lambda=8.2; a=0.64; n=0.2128\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << '\n';
    return 1;
  }
}
