import numpy as np

import mcdc
import mcdc.numba_types as type_
from mcdc.constant import EVENT_GEOMETRY_CROSSING, PARTICLE_PROTON
from mcdc.transport.geometry import locate_particle
from mcdc.transport.simulation import clamp_bfp_lateral_displacement


def test_locate_particle_without_material_speed(prepare_simulation):
    material = mcdc.Material.multigroup(capture=np.array([1.0]))
    boundary = mcdc.Surface.PlaneX(x=0.0)
    universe = mcdc.Universe(cells=[mcdc.Cell(region=+boundary, fill=material)])
    root_cell = mcdc.Cell(fill=universe, translation=[5.0, 0.0, 0.0])
    simulation_container, data = prepare_simulation(cells=[root_cell])
    simulation = simulation_container[0]

    particle_container = np.zeros(1, dtype=type_.particle)
    particle = particle_container[0]
    particle["x"] = 6.0
    particle["ux"] = 1.0
    particle["cell_ID"] = -1
    particle["material_ID"] = -1
    original_coordinates = tuple(
        particle[field] for field in ("x", "y", "z", "t", "ux", "uy", "uz")
    )

    found = locate_particle(particle_container, simulation, data)

    assert found
    assert particle["cell_ID"] == root_cell.ID
    assert particle["material_ID"] == material.ID
    assert (
        tuple(particle[field] for field in ("x", "y", "z", "t", "ux", "uy", "uz"))
        == original_coordinates
    )


def test_bfp_lateral_displacement_stops_at_boundary(prepare_simulation):
    material = mcdc.Material.multigroup(capture=np.array([0.0]))
    boundary = mcdc.Surface.PlaneX(x=1.0, boundary_condition="vacuum")
    cell = mcdc.Cell(region=-boundary, fill=material)
    simulation_container, data = prepare_simulation(cells=[cell])

    incident_container = np.zeros(1, dtype=type_.particle)
    incident = incident_container[0]
    incident["x"] = 0.9
    incident["ux"] = 0.0
    incident["uy"] = 0.0
    incident["uz"] = 1.0
    incident["cell_ID"] = cell.ID
    incident["material_ID"] = material.ID
    incident["surface_ID"] = -1
    incident["particle_type"] = PARTICLE_PROTON
    incident["E"] = 1.0e6

    particle_container = incident_container.copy()
    particle_container[0]["x"] = 1.2

    hit_boundary = clamp_bfp_lateral_displacement(
        particle_container, incident_container, simulation_container[0], data
    )

    assert hit_boundary
    assert particle_container[0]["x"] == 1.0
    assert particle_container[0]["surface_ID"] == boundary.ID
    assert particle_container[0]["event"] & EVENT_GEOMETRY_CROSSING
