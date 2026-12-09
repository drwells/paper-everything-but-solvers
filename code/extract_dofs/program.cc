#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <iostream>

using namespace dealii;

namespace Bench
{
  using namespace dealii;

  template <int dim, int spacedim>
  void
  extract_locally_relevant_dofs(const DoFHandler<dim, spacedim> &dof_handler)
  {
    std::vector<types::global_dof_index> dof_indices;
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          dof_indices.resize(cell->get_fe().n_dofs_per_cell());
          cell->get_dof_indices(dof_indices);
        }
  }



  template <int test_case, int dim>
  void
  test(const Triangulation<dim> &tria, const FiniteElement<dim> &fe)
  {
    (void)test_case;
    DoFHandler<dim> dof_handler(tria);
    dof_handler.distribute_dofs(fe);

    std::cout << fe.get_name() << std::endl;
    std::cout << "  Number of cells = " << tria.n_active_cells() << std::endl;
    std::cout << "  Number of DoFs  = " << dof_handler.n_dofs() << std::endl;

    for (unsigned int i = 0; i < 250; ++i)
      extract_locally_relevant_dofs(dof_handler);
  }
} // namespace Bench


int
main(int argc, char **argv)
{
  {
    Triangulation<3> tria;
    GridGenerator::subdivided_hyper_rectangle_with_simplices(
      tria, {20u, 20u, 20u}, Point<3>(), Point<3>(1.0, 1.0, 1.0));

    FE_SimplexP<3> fe(2);
    Bench::test<10, 3>(tria, fe);
  }

  {
    Triangulation<3> tria;
    GridGenerator::subdivided_hyper_rectangle_with_simplices(
      tria, {20u, 20u, 20u}, Point<3>(), Point<3>(1.0, 1.0, 1.0));

    FESystem<3> fe(FE_SimplexP<3>(2), 3);
    Bench::test<3 * 10, 3>(tria, fe);
  }

  {
    Triangulation<3> tria;
    GridGenerator::subdivided_hyper_rectangle(tria,
                                              {100u, 20u, 20u},
                                              Point<3>(),
                                              Point<3>(1.0, 1.0, 1.0));

    FE_Q<3> fe(2);
    Bench::test<27, 3>(tria, fe);
  }

  {
    Triangulation<3> tria;
    GridGenerator::subdivided_hyper_rectangle(tria,
                                              {100u, 20u, 20u},
                                              Point<3>(),
                                              Point<3>(1.0, 1.0, 1.0));

    FESystem<3> fe(FE_Q<3>(2), 3);
    Bench::test<3 * 27, 3>(tria, fe);
  }
}
