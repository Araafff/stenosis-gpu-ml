#pragma once
namespace physical {
inline double Q=3e-05;
inline constexpr double H=0.003;
inline constexpr double RHO=1060.0;
inline constexpr double MUN=0.0035;
inline constexpr double MU0=0.16;
inline constexpr double MUINF=0.0035;
inline constexpr double LAMBDA=8.2;
inline constexpr double A=0.64;
inline constexpr double NEXP=0.2128;
#ifndef BATCH_DT_SCALE
#error "Declared batch timestep scale required"
#endif
inline constexpr double DT_N2=0.02/BATCH_DT_SCALE;
inline constexpr double MONITOR=0.1;
inline constexpr double MAX_TIME=15.0;
inline constexpr double UTOL=1e-08;
inline constexpr double WTOL=1e-06;
inline constexpr double PTOL=1e-07;
inline constexpr double MUTOL=1e-07;
inline constexpr double ONESTEPTOL=1e-07;
inline constexpr double CLOSURETOL=1e-06;
inline constexpr double CHECKS=5;
inline constexpr double MAX_MACH=0.05;
inline constexpr double MAX_DENSITY_RANGE=0.01;
inline constexpr double CENTRE=8.0;
inline double HALFWIDTH=1.0;
inline constexpr double WALL_START=0.5,WALL_END=19.5;
inline constexpr int WALL_INTERVALS=760;
inline constexpr double BASE_MIN=0.0,BASE_MAX=20.0;
inline constexpr double EXT_MIN=-4.0,EXT_MAX=28.0;
}
