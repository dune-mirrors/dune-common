// -*- tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 2 -*-
// vi: set et ts=4 sw=2 sts=2:
// SPDX-FileCopyrightInfo: Copyright © DUNE Project contributors, see file LICENSE.md in module root
// SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception
#include <config.h>

#include <array>
#include <cstddef>
#include <vector>

#include <dune/common/dynmatrix.hh>
#include <dune/common/dynvector.hh>
#include <dune/common/fmatrix.hh>
#include <dune/common/fvector.hh>
#include <dune/common/scalarmatrixview.hh>
#include <dune/common/scalarvectorview.hh>
#include <dune/common/concepts/multidimensional.hh>
#include <dune/common/concepts/archetypes/multidimensional.hh>
#include <dune/common/std/extents.hh>
#include <dune/common/std/mdarray.hh>
#include <dune/common/std/mdspan.hh>
#include <dune/common/test/testsuite.hh>

using namespace Dune;

// Generic algorithms restricted to the interface of `Concept::MultiDimensional`.
// They are instantiated with the archetype to check this restriction.

template <Concept::MultiDimensionalOfRank<2> M>
auto sumOfEntries (const M& m)
{
  typename M::value_type s = 0;
  for (typename M::index_type i = 0; i < m.extent(0); ++i)
    for (typename M::index_type j = 0; j < m.extent(1); ++j)
      s += m[std::array{i,j}];
  return s;
}

template <Concept::MultiDimensionalOfRank<2> M>
void fill (M& m)
{
  for (typename M::index_type i = 0; i < m.extent(0); ++i)
    for (typename M::index_type j = 0; j < m.extent(1); ++j)
      m[std::array{i,j}] = j;
}

// Overloads for a specific rank are preferred over the rank-independent overload
template <Concept::MultiDimensional T>
constexpr int rankOverload (const T&) { return -1; }

template <Concept::MultiDimensionalOfRank<2> T>
constexpr int rankOverload (const T&) { return 2; }


int main ()
{
  TestSuite testSuite;

  // models of the concept
  static_assert(Concept::Extents<Std::extents<int,2,3>>);
  static_assert(Concept::Extents<Std::dims<2>>);
  static_assert(Concept::MultiDimensional<FieldVector<double,3>>);
  static_assert(Concept::MultiDimensional<FieldMatrix<double,2,3>>);
  static_assert(Concept::MultiDimensional<DynamicVector<double>>);
  static_assert(Concept::MultiDimensional<DynamicMatrix<double>>);
  static_assert(Concept::MultiDimensional<Impl::ScalarVectorView<double>>);
  static_assert(Concept::MultiDimensional<Impl::ScalarMatrixView<double>>);
  static_assert(Concept::MultiDimensional<Std::mdspan<double,Std::dims<3>>>);
  static_assert(Concept::MultiDimensional<Std::mdarray<double,Std::extents<int,2,2>>>);
  static_assert(Concept::MultiDimensional<Concept::Archetypes::MultiDimensional<const double,Std::dims<2>>>);

  static_assert(not Concept::MultiDimensional<double>);
  static_assert(not Concept::MultiDimensional<std::vector<double>>);
  static_assert(not Concept::MultiDimensional<std::array<double,3>>);
  static_assert(not Concept::MultiDimensional<FieldMatrix<double,2,3>&>);

  // models with fixed rank
  static_assert(Concept::MultiDimensionalOfRank<FieldVector<double,3>,1>);
  static_assert(Concept::MultiDimensionalOfRank<DynamicVector<double>,1>);
  static_assert(Concept::MultiDimensionalOfRank<FieldMatrix<double,2,3>,2>);
  static_assert(Concept::MultiDimensionalOfRank<DynamicMatrix<double>,2>);
  static_assert(Concept::MultiDimensionalOfRank<Std::mdspan<double,Std::dims<3>>,3>);
  static_assert(not Concept::MultiDimensionalOfRank<FieldMatrix<double,2,3>,1>);
  static_assert(not Concept::MultiDimensionalOfRank<std::vector<double>,1>);

  // overload resolution by rank
  static_assert(rankOverload(FieldMatrix<double,2,3>{}) == 2);
  static_assert(rankOverload(FieldVector<double,3>{}) == -1);

  { // generic algorithms instantiated with models of the concept
    FieldMatrix<double,2,3> fm{{1,2,3},{4,5,6}};
    testSuite.check(sumOfEntries(fm) == 21);
    fill(fm);
    testSuite.check(fm == FieldMatrix<double,2,3>{{0,1,2},{0,1,2}});

    DynamicMatrix<double> dm(3,4);
    fill(dm);
    testSuite.check(sumOfEntries(dm) == 3*6);

    std::array<double,12> data{};
    Std::mdspan<double,Std::dims<2>> span(data.data(), 4, 3);
    fill(span);
    testSuite.check(sumOfEntries(span) == 4*3);
  }

  { // generic algorithms instantiated with the archetype
    std::array<double,6> data{1,2,3,4,5,6};
    Concept::Archetypes::MultiDimensional<double,Std::extents<int,2,3>> a{data.data()};
    testSuite.check(sumOfEntries(a) == 21);
    fill(a);
    testSuite.check(sumOfEntries(a) == 6);

    Concept::Archetypes::MultiDimensional<const double,Std::dims<2>> b{data.data(), Std::dims<2>(3,2)};
    testSuite.check(sumOfEntries(b) == 6);
  }

  return testSuite.exit();
}
