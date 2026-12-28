//  Copyright 2026 Juan S. Cely G.
//  Licensed under the Apache License, Version 2.0 (see LICENSE)

#include "gaitos_dynamics/OsqpSolver.hpp"

#include <osqp.h>

#include <algorithm>

namespace gaitos_dynamics
{

namespace
{
// Two OSQP APIs: 1.x (ROS rolling and lyrical: OSQPSolver, OSQPCscMatrix, osqp_update_data_*) and
// 0.6 (ROS jazzy: OSQPWorkspace, csc, OSQPData, osqp_update_P_A...). osqp_api_types.h, and so its
// include guard, only exists in 1.x. The rest of this file uses the names below.
#ifdef OSQP_API_TYPES_H
using Float = OSQPFloat;
using Int = OSQPInt;
using CscMatrix = OSQPCscMatrix;
using Workspace = OSQPSolver;
#else
using Float = c_float;
using Int = c_int;
using CscMatrix = csc;
using Workspace = OSQPWorkspace;
#endif

void set_csc(CscMatrix * M, Int rows, Int cols, Int nnz, Float * x, Int * i, Int * p)
{
#ifdef OSQP_API_TYPES_H
  OSQPCscMatrix_set_data(M, rows, cols, nnz, x, i, p);
#else
  M->m = rows;
  M->n = cols;
  M->nzmax = nnz;
  M->x = x;
  M->i = i;
  M->p = p;
  M->nz = -1;  // compressed columns, not triplets
#endif
}

void set_options(OSQPSettings & s, bool verbose, bool polish)
{
#ifdef OSQP_API_TYPES_H
  s.warm_starting = 1;
  s.polishing = polish ? 1 : 0;
#else
  s.warm_start = 1;
  s.polish = polish ? 1 : 0;
#endif
  s.verbose = verbose ? 1 : 0;
}

/// osqp_setup; OSQP 0.6 copies the data into its workspace, so the const_casts are only for its
/// non-const OSQPData fields
Int setup(Workspace ** w, CscMatrix * P, const Float * q, CscMatrix * A, const Float * l,
  const Float * u, Int m, Int n, const OSQPSettings * settings)
{
#ifdef OSQP_API_TYPES_H
  return osqp_setup(w, P, q, A, l, u, m, n, settings);
#else
  OSQPData data{n, m, P, A, const_cast<Float *>(q), const_cast<Float *>(l),
    const_cast<Float *>(u)};
  return osqp_setup(w, &data, settings);
#endif
}

/// New values of P and A (same pattern) and of q, l, u
void update(Workspace * w, const Float * Px, Int P_nnz, const Float * Ax, Int A_nnz,
  const Float * q, const Float * l, const Float * u)
{
#ifdef OSQP_API_TYPES_H
  osqp_update_data_mat(w, Px, OSQP_NULL, P_nnz, Ax, OSQP_NULL, A_nnz);
  osqp_update_data_vec(w, q, l, u);
#else
  osqp_update_P_A(w, Px, OSQP_NULL, P_nnz, Ax, OSQP_NULL, A_nnz);
  osqp_update_lin_cost(w, q);
  osqp_update_bounds(w, l, u);
#endif
}

void warm_start_x(Workspace * w, const Float * x)
{
#ifdef OSQP_API_TYPES_H
  osqp_warm_start(w, x, OSQP_NULL);
#else
  osqp_warm_start_x(w, x);
#endif
}

/// Compressed sparse column storage owned by us (OSQP only references it)
struct Csc
{
  std::vector<Float> x;
  std::vector<Int> i;
  std::vector<Int> p;
  CscMatrix m{};

  /// Build from a dense matrix; upper: keep only the upper triangle (P of OSQP)
  void build(const Eigen::MatrixXd & d, bool upper)
  {
    x.clear();
    i.clear();
    p.assign(static_cast<std::size_t>(d.cols() + 1), 0);
    for (Eigen::Index c = 0; c < d.cols(); ++c) {
      const Eigen::Index last = upper ? std::min(c, d.rows() - 1) : d.rows() - 1;
      for (Eigen::Index r = 0; r <= last; ++r) {
        // P keeps every upper entry so that its pattern does not change between calls
        if (upper || d(r, c) != 0.0) {
          x.push_back(d(r, c));
          i.push_back(static_cast<Int>(r));
        }
      }
      p[static_cast<std::size_t>(c + 1)] = static_cast<Int>(x.size());
    }
    point(d.rows(), d.cols());
  }

  /// Point m to the storage (again after a move)
  void point(Eigen::Index rows, Eigen::Index cols)
  {
    set_csc(&m, static_cast<Int>(rows), static_cast<Int>(cols), static_cast<Int>(x.size()),
      x.data(), i.data(), p.data());
  }

  bool same_pattern(const Csc & o) const {return i == o.i && p == o.p;}
};
}  // namespace

struct OsqpSolver::Impl
{
  Workspace * solver{nullptr};
  Csc P;
  Csc A;
  Eigen::Index n{-1};
  Eigen::Index m{-1};

  ~Impl() {clear();}
  void clear()
  {
    if (solver) {
      osqp_cleanup(solver);
      solver = nullptr;
    }
  }
};

OsqpSolver::OsqpSolver()
: impl_(std::make_unique<Impl>()) {}

OsqpSolver::~OsqpSolver() = default;

void OsqpSolver::reset()
{
  impl_->clear();
}

OsqpSolver::Result OsqpSolver::solve(
  const Eigen::MatrixXd & P, const Eigen::VectorXd & q, const Eigen::MatrixXd & A,
  const Eigen::VectorXd & l, const Eigen::VectorXd & u, Eigen::VectorXd & x)
{
  auto & s = *impl_;
  Csc p_new, a_new;
  p_new.build(P, true);
  a_new.build(A, false);
  // OSQP uses +-OSQP_INFTY for missing bounds
  const Eigen::VectorXd lo = l.cwiseMax(-OSQP_INFTY);
  const Eigen::VectorXd hi = u.cwiseMin(OSQP_INFTY);

  Result r;
  const bool reuse = s.solver && s.n == P.rows() && s.m == A.rows() &&
    p_new.same_pattern(s.P) && a_new.same_pattern(s.A);
  if (reuse) {
    s.P.x = p_new.x;
    s.A.x = a_new.x;
    update(s.solver, s.P.x.data(), static_cast<Int>(s.P.x.size()), s.A.x.data(),
      static_cast<Int>(s.A.x.size()), q.data(), lo.data(), hi.data());
  } else {
    s.clear();
    s.P = std::move(p_new);
    s.A = std::move(a_new);
    // The matrices moved: point them to their (moved) storage again
    s.P.point(P.rows(), P.cols());
    s.A.point(A.rows(), A.cols());
    OSQPSettings settings;
    osqp_set_default_settings(&settings);
    set_options(settings, settings_.verbose, settings_.polishing);
    settings.max_iter = settings_.max_iterations;
    settings.eps_abs = settings_.eps_abs;
    settings.eps_rel = settings_.eps_rel;
    if (setup(&s.solver, &s.P.m, q.data(), &s.A.m, lo.data(), hi.data(),
      static_cast<Int>(A.rows()), static_cast<Int>(P.rows()), &settings) != 0)
    {
      s.clear();
      return r;
    }
    s.n = P.rows();
    s.m = A.rows();
    if (x.size() == P.rows()) {
      warm_start_x(s.solver, x.data());
    }
  }
  if (osqp_solve(s.solver) != 0) {
    return r;
  }
  const OSQPInfo * info = s.solver->info;
  r.status = static_cast<int>(info->status_val);
  r.iterations = static_cast<int>(info->iter);
#ifdef OSQP_API_TYPES_H
  r.primal_residual = info->prim_res;
  r.dual_residual = info->dual_res;
#else
  r.primal_residual = info->pri_res;
  r.dual_residual = info->dua_res;
#endif
  r.converged = info->status_val == OSQP_SOLVED || info->status_val == OSQP_SOLVED_INACCURATE ||
    info->status_val == OSQP_MAX_ITER_REACHED;
  if (r.converged) {
    x = Eigen::Map<const Eigen::VectorXd>(s.solver->solution->x, P.rows());
  }
  r.converged = info->status_val == OSQP_SOLVED || info->status_val == OSQP_SOLVED_INACCURATE;
  return r;
}

}  // namespace gaitos_dynamics
