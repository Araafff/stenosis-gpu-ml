/*  Lattice Boltzmann sample, written in C++, using the OpenLB
 *  library
 *
 *  Copyright (C) 2007, 2012 Jonas Latt, Mathias J. Krause
 *  Vojtech Cvrcek, Peter Weisbrod
 *  E-mail contact: info@openlb.net
 *  The most recent release of OpenLB can be downloaded at
 *  <http://www.openlb.net/>
 *
 *  This program is free software; you can redistribute it and/or
 *  modify it under the terms of the GNU General Public License
 *  as published by the Free Software Foundation; either version 2
 *  of the License, or (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public
 *  License along with this program; if not, write to the Free
 *  Software Foundation, Inc., 51 Franklin Street, Fifth Floor,
 *  Boston, MA  02110-1301, USA.
 */

/* poiseuille2d.cpp:
 * This example examines a 2D Poiseuille flow
 * It illustrates the usage of different flow setups, boundary conditions
 * and computation of error norms.
 * The following simulation options can be combined freely:
 * - if the compiler flag ENABLE_MRT is set, mrt collision operators are used
 * - forced/ nonForced flow
 * - different boundary conditions
 * - simulation only or eoc convergence analysis
 */

// the main code of the simulation is in poiseuille2d.h as it is also used by the
// example poiseuille2dEoc

// set flag in order to use mrt collision operators instead of bgk
//#define ENABLE_MRT

#include "case.h"

// simulation method as former main method, runs the simulation for the parameter N
// decided whether eoc anlysis or not
int main( int argc, char* argv[] )
{
  OstreamManager clout(std::cout,"simulatePoiseuille");

  initialize(&argc, &argv);
  singleton::directories().setOutputDir("./tmp/");

  MyCase::ParametersD myCaseParameters;
  {
    using namespace olb::parameters;
    myCaseParameters.set<RESOLUTION>(8);
    myCaseParameters.set<DOMAIN_EXTENT>({2., 1.});
    myCaseParameters.set<PHYS_CHAR_VELOCITY>(1.0);
    myCaseParameters.set<REYNOLDS>(10);
    myCaseParameters.set<LATTICE_RELAXATION_TIME>(0.8);
    myCaseParameters.set<MAX_PHYS_T>(0.1);
    myCaseParameters.set<PHYS_CHAR_DENSITY>(1.0);
    myCaseParameters.set<TUNER_PARAM>(0.5);

    myCaseParameters.set<FLOW_TYPE>(FlowType::nonForced);
    myCaseParameters.set<BOUNDARY_TYPE>(BoundaryType::interpolated);

    myCaseParameters.set<CONVERGENCE_PRECISION>(1e-9);
    myCaseParameters.set<CONVERGED>(false);
    myCaseParameters.set<CONV_ITER>(0.25);
    myCaseParameters.set<VTK_ENABLED>(false);
    myCaseParameters.set<GNUPLOT_ENABLED>(false);
    myCaseParameters.set<COMPUTE_ERROR>(true);

    myCaseParameters.set<PHYS_VTK_ITER_T>([&] {
      return myCaseParameters.get<MAX_PHYS_T>()/20.;
    });

    myCaseParameters.set<PHYS_STAT_ITER_T>([&] {
      return myCaseParameters.get<MAX_PHYS_T>()/20.;
    });

  }
  myCaseParameters.fromCLI(argc, argv);

  /// === Step 3: Create Mesh ===
  Mesh mesh = createMesh(myCaseParameters);

  /// === Step 4: Create Case ===
  MyCase myCase(myCaseParameters, mesh);
  if (myCase.getLattice(NavierStokes{}).getBlock(0).getPlatform()!=Platform::GPU_CUDA)
    throw std::runtime_error("CPU fallback refused");
  std::cout << "GPU_BLOCK_ALLOCATION_CONFIRMED official example" << std::endl;

  /// === Step 5: Prepare Geometry ===
  prepareGeometry(myCase);

  /// === Step 6: Prepare Lattice ===
  prepareLattice(myCase);

  /// === Step 7: Set Initial Conditions ===
  setInitialValues(myCase);

  /// === Step 8: Simulate ===
  simulate(myCase);
}
