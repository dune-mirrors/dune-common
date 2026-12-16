// -*- tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 2 -*-
// vi: set et ts=4 sw=2 sts=2:
// SPDX-FileCopyrightInfo: Copyright © DUNE Project contributors, see file LICENSE.md in module root
// SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception
#include <config.h>

#include <array>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <span>
#include <type_traits>
#include <vector>

#include <dune/common/dynmatrix.hh>
#include <dune/common/dynvector.hh>
#include <dune/common/fmatrix.hh>
#include <dune/common/fvector.hh>
#include <dune/common/multidimensional.hh>
#include <dune/common/rangeutilities.hh>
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

template <Concept::MultiDimensionalViewable T>
double sumOfAllEntries (const T& t)
{
  double s = 0;
  for (const auto& e : entriesOf(t))
    s += e;
  return s;
}

template <Concept::MultiDimensionalViewable T>
double sumOfAllEntriesByIndex (const T& t)
{
  const auto& md = asMultiDimensional(t);
  double s = 0;
  for (const auto& i : indicesOf(md))
    s += md[i];
  return s;
}

template <Concept::MultiDimensionalViewableOfRank<2> T>
void fillRows (T& t)
{
  for (auto&& row : rowsOf(t)) {
    double j = 0;
    for (auto&& e : row)
      e = j++;
  }
}

// Matrix-vector product written with the indices provided by the iterators of
// `rowsOf` and of the rows, in the style of the sparse matrices
template <Concept::MultiDimensionalViewableOfRank<2> M>
std::vector<double> multiply (const M& m, const std::vector<double>& x)
{
  std::vector<double> y(x.size() == 0 ? 0 : asMultiDimensional(m).extent(0), 0.0);
  for (auto&& [row, i] : sparseRange(rowsOf(m)))
    for (auto&& [m_ij, j] : sparseRange(row))
      y[i] += m_ij * x[j];
  return y;
}

// Sum of the entries weighted by their multi-index, using the indices of `entriesOf`
template <Concept::MultiDimensionalViewableOfRank<2> M>
double weightedSum (const M& m)
{
  double s = 0;
  for (auto&& [m_ij, ij] : sparseRange(entriesOf(m)))
    s += m_ij * (10*ij[0] + ij[1]);
  return s;
}

// A container with `data()` and `size()`, where `size()` does not count the elements
// behind `data()`, like `VariableBlockVector` in dune-istl. It must not be viewed as a
// contiguous range of its elements.
struct BlockedStorage
{
  std::vector<double> entries;
  std::vector<std::span<double>> blocks;

  double* data () { return entries.data(); }
  const double* data () const { return entries.data(); }
  std::size_t size () const { return blocks.size(); }
  auto begin () { return blocks.begin(); }
  auto end () { return blocks.end(); }
  auto begin () const { return blocks.begin(); }
  auto end () const { return blocks.end(); }
};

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

  // types accepted by asMultiDimensional
  static_assert(Concept::MultiDimensionalViewable<FieldMatrix<double,2,3>>);
  static_assert(Concept::MultiDimensionalViewable<std::vector<double>&>);
  static_assert(Concept::MultiDimensionalViewable<const std::array<double,3>&>);
  static_assert(Concept::MultiDimensionalViewable<std::span<double>>);
  static_assert(Concept::MultiDimensionalViewable<std::vector<double>>);
  static_assert(Concept::MultiDimensionalViewable<double[3]>);
  static_assert(not Concept::MultiDimensionalViewable<double>);
  static_assert(not Concept::MultiDimensionalViewable<BlockedStorage>);

  static_assert(Concept::MultiDimensionalViewableOfRank<std::vector<double>,1>);
  static_assert(Concept::MultiDimensionalViewableOfRank<const std::array<double,3>&,1>);
  static_assert(Concept::MultiDimensionalViewableOfRank<FieldMatrix<double,2,3>,2>);
  static_assert(not Concept::MultiDimensionalViewableOfRank<std::vector<double>,2>);
  static_assert(not Concept::MultiDimensionalViewableOfRank<double,0>);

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

  { // asMultiDimensional
    FieldMatrix<double,2,3> fm{{1,2,3},{4,5,6}};
    testSuite.check(&asMultiDimensional(fm) == &fm, "asMultiDimensional(lvalue) returns reference");
    static_assert(std::is_same_v<decltype(asMultiDimensional(FieldVector<double,2>{})), FieldVector<double,2>>);

    std::vector<double> vec{1,2,3,4};
    auto mvec = asMultiDimensional(vec);
    static_assert(std::is_same_v<decltype(mvec), Std::mdspan<double,Std::dims<1>>>);
    testSuite.check(mvec.extent(0) == 4);
    testSuite.check(&mvec[std::array{2}] == &vec[2]);

    const std::array<double,3> arr{1,2,3};
    auto marr = asMultiDimensional(arr);
    static_assert(std::is_same_v<decltype(marr), Std::mdspan<const double,Std::extents<std::size_t,3>>>);
    testSuite.check(marr[std::array{1}] == 2);

    auto mspan = asMultiDimensional(std::span<double,4>{vec});
    static_assert(decltype(mspan)::static_extent(0) == 4);
  }

  { // indexSpaceSize differs from size() for matrices
    FieldMatrix<double,2,3> fm;
    testSuite.check(fm.size() == 2);
    testSuite.check(indexSpaceSize(fm) == 6);
    testSuite.check(indexSpaceSize(DynamicMatrix<double>(4,5)) == 20);
    testSuite.check(indexSpaceSize(std::vector<double>(7)) == 7);
    testSuite.check(indexSpaceSize(Std::mdarray<double,Std::extents<int,2,3,4>>{}) == 24);
  }

  { // indicesOf
    std::vector<std::array<std::size_t,3>> indices;
    for (const auto& i : indicesOf(Std::mdarray<double,Std::extents<std::size_t,2,1,3>>{}))
      indices.push_back(i);
    testSuite.check(indices.size() == 6);
    testSuite.check(indices.front() == std::array<std::size_t,3>{0,0,0});
    testSuite.check(indices[1] == std::array<std::size_t,3>{0,0,1});
    testSuite.check(indices[3] == std::array<std::size_t,3>{1,0,0});
    testSuite.check(indices.back() == std::array<std::size_t,3>{1,0,2});

    std::size_t count = 0;
    for ([[maybe_unused]] const auto& i : indicesOf(Std::mdarray<double,Std::extents<int>>{}))
      ++count;
    testSuite.check(count == 1, "rank-0 index space has one index");

    count = 0;
    for ([[maybe_unused]] const auto& i : indicesOf(DynamicMatrix<double>(0,3)))
      ++count;
    testSuite.check(count == 0, "empty index space has no index");
  }

  { // entriesOf and rowsOf
    FieldMatrix<double,2,3> fm{{1,2,3},{4,5,6}};
    testSuite.check(entriesOf(fm).size() == 6);
    testSuite.check(sumOfAllEntries(fm) == 21);
    testSuite.check(sumOfAllEntriesByIndex(fm) == 21);

    std::vector<double> vec{1,2,3,4};
    testSuite.check(sumOfAllEntries(vec) == 10);
    testSuite.check(sumOfAllEntriesByIndex(vec) == 10);

    for (auto& e : entriesOf(vec))
      e = 1;
    testSuite.check(sumOfAllEntries(vec) == 4);

    std::size_t numRows = 0;
    for (auto&& row : rowsOf(fm)) {
      static_assert(Concept::MultiDimensionalOfRank<std::remove_cvref_t<decltype(row)>,1>);
      testSuite.check(row.size() == 3);
      testSuite.check(row.extent(0) == 3);
      ++numRows;
    }
    testSuite.check(numRows == 2);

    fillRows(fm);
    testSuite.check(fm == FieldMatrix<double,2,3>{{0,1,2},{0,1,2}});

    DynamicMatrix<double> dm(3,4);
    fillRows(dm);
    testSuite.check(sumOfAllEntries(dm) == 3*6);
  }

  { // indices provided by the iterators of rowsOf, the rows, and entriesOf
    FieldMatrix<double,2,3> fm{{1,2,3},{4,5,6}};
    const std::vector<double> x{1,1,1};
    testSuite.check(multiply(fm, x) == std::vector<double>{6,15});
    testSuite.check(weightedSum(fm) == 1*0 + 2*1 + 3*2 + 4*10 + 5*11 + 6*12);

    std::size_t count = 0;
    for (auto it = rowsOf(fm).begin(); it != rowsOf(fm).end(); ++it, ++count) {
      testSuite.check(std::size_t(it.index()) == count, "row index");
      auto row = *it;
      std::size_t j = 0;
      for (auto jt = row.begin(); jt != row.end(); ++jt, ++j) {
        testSuite.check(std::size_t(jt.index()) == j, "column index");
        testSuite.check(*jt == fm[count][j]);
      }
    }

    // the multi-index is returned by value
    auto it = entriesOf(fm).begin();
    static_assert(std::is_same_v<decltype(it.index()), std::array<std::size_t,2>>);
    ++it; ++it; ++it;
    testSuite.check(it.index() == std::array<std::size_t,2>{1,0});
    testSuite.check(*it == 4);

    // writing through the indexed ranges
    DynamicMatrix<double> dm(2,2);
    for (auto&& [e, ij] : sparseRange(entriesOf(dm)))
      e = 10*ij[0] + ij[1];
    testSuite.check(dm == DynamicMatrix<double>{{0,1},{10,11}});
    for (auto&& [row, i] : sparseRange(rowsOf(dm)))
      for (auto&& [e, j] : sparseRange(row))
        e = (i == j);
    testSuite.check(dm == DynamicMatrix<double>{{1,0},{0,1}});

    // contiguous ranges and mdspan
    std::vector<double> vec{1,2,3};
    std::size_t k = 0;
    for (auto&& [e, i] : sparseRange(entriesOf(vec)))
      testSuite.check(i[0] == k++ && e == vec[i[0]]);
    std::array<double,6> data{1,2,3,4,5,6};
    Std::mdspan<const double,Std::dims<2>> span(data.data(), 2, 3);
    testSuite.check(multiply(span, x) == std::vector<double>{6,15});
    testSuite.check(weightedSum(span) == weightedSum(fm));

    // iterators are default constructible and the ranges are forward ranges
    static_assert(std::ranges::random_access_range<decltype(rowsOf(fm))>);
    static_assert(std::ranges::forward_range<decltype(entriesOf(fm))>);
    static_assert(std::ranges::sized_range<decltype(entriesOf(fm))>);
    static_assert(std::ranges::forward_range<decltype(indicesOf(fm))>);
    static_assert(std::ranges::forward_range<decltype(*rowsOf(fm).begin())>);
    testSuite.check(std::distance(entriesOf(fm).begin(), entriesOf(fm).end()) == 6);
    testSuite.check(std::distance(indicesOf(fm).begin(), indicesOf(fm).end()) == 6);
    auto it2 = entriesOf(fm).begin();
    testSuite.check(*it2++ == 1 && *it2 == 2, "postfix increment");
  }

  { // generic algorithms instantiated with the archetype
    std::array<double,6> data{1,2,3,4,5,6};
    Concept::Archetypes::MultiDimensional<double,Std::extents<int,2,3>> a{data.data()};
    testSuite.check(sumOfEntries(a) == 21);
    fill(a);
    testSuite.check(sumOfEntries(a) == 6);

    Concept::Archetypes::MultiDimensional<const double,Std::dims<2>> b{data.data(), Std::dims<2>(3,2)};
    testSuite.check(sumOfEntries(b) == 6);

    // the utilities use only the interface of the concept
    testSuite.check(sumOfAllEntries(a) == 6);
    testSuite.check(sumOfAllEntriesByIndex(a) == 6);
    testSuite.check(indexSpaceSize(a) == 6);
    fillRows(a);
    testSuite.check(sumOfAllEntries(a) == 6);

    Concept::Archetypes::MultiDimensional<const double,Std::dims<1>> c{data.data(), Std::dims<1>(6)};
    testSuite.check(sumOfAllEntries(c) == 6);

    // the indexed ranges use only the interface of the concept
    std::array<double,6> data2{1,2,3,4,5,6};
    Concept::Archetypes::MultiDimensional<const double,Std::extents<int,2,3>> d{data2.data()};
    testSuite.check(multiply(d, std::vector<double>{1,1,1}) == std::vector<double>{6,15});
    testSuite.check(weightedSum(d) == 1*0 + 2*1 + 3*2 + 4*10 + 5*11 + 6*12);
  }

  return testSuite.exit();
}
